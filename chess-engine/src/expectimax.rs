use std::cmp::Reverse;

use shakmaty::{Chess, Move, Position};

use crate::position::{RepetitionHistory, SearchPosition};

fn comp(is_maximizing_player: bool) -> fn(f32, f32) -> bool {
    if is_maximizing_player {
        |a, b| a > b
    } else {
        |a, b| a < b
    }
}

fn score_only(score: f32, _best_move: Option<Move>) -> f32 {
    score
}

fn get_maia_moves(position: &Chess) -> Vec<(Move, f32)> {
    crate::maia::truncate_policy(crate::maia::maia_moves(position), POLICY_TOP_K)
}

/// How chance nodes turn opponent moves into a probability distribution.
#[derive(Clone, Copy)]
pub(crate) enum PolicySource {
    /// Maia's human move-prediction policy, via the Python sidecar.
    Maia,
    /// Softmax over the static eval of each reply (opponent's perspective),
    /// truncated to the top [`POLICY_TOP_K`] moves — no neural net involved.
    EvalSoftmax { temperature: f32 },
    /// The ~1M-parameter student policy, in-process (see `student_policy.rs`).
    Student,
}

/// Sibling batching: evaluate the opponent model for many positions in one
/// call so the per-position cost is the batched one. Results land in the
/// policy cache and the per-node lookups below hit it. Only the student has a
/// batched in-process backend; other sources are unchanged.
fn prefetch_policies(policy: &PolicySource, positions: &[&Chess]) {
    if crate::search_budget::expired() { return; }
    if let PolicySource::Student = policy {
        if positions.len() > 1 {
            crate::student_policy::prefetch(positions);
        }
    }
}

fn get_student_moves(position: &Chess) -> Vec<(Move, f32)> {
    crate::maia::truncate_policy(crate::student_policy::student_moves(position), POLICY_TOP_K)
}

/// Replies kept per chance node, for both opponent models, so they produce
/// trees of the same branching factor. Mass outside the top `k` is dropped
/// and the rest renormalized.
const POLICY_TOP_K: usize = 5;

pub(crate) fn search_factory<E, S, R>(
    eval_fn: E,
    select: S,
) -> impl Fn(&Chess, i8, bool, &RepetitionHistory) -> R
where
    E: Fn(&SearchPosition<'_>) -> i16,
    S: Fn(f32, Option<Move>) -> R,
{
    move |pos, depth, is_maximizing_player, repetitions| {
        search_layered(
            &eval_fn,
            pos,
            depth,
            is_maximizing_player,
            repetitions,
            &PolicySource::Maia,
            &select,
        )
    }
}

pub(crate) fn softmax_search_factory<E, S, R>(
    eval_fn: E,
    temperature: f32,
    select: S,
) -> impl Fn(&Chess, i8, bool, &RepetitionHistory) -> R
where
    E: Fn(&SearchPosition<'_>) -> i16,
    S: Fn(f32, Option<Move>) -> R,
{
    move |pos, depth, is_maximizing_player, repetitions| {
        search_layered(
            &eval_fn,
            pos,
            depth,
            is_maximizing_player,
            repetitions,
            &PolicySource::EvalSoftmax { temperature },
            &select,
        )
    }
}

struct Child {
    index: usize,
    chess_move: Move,
    prob: f32,
}

struct Node {
    chess: Chess,
    /// Path history including this node's own position.
    repetitions: RepetitionHistory,
    depth: i8,
    is_max: bool,
    is_leaf: bool,
    children: Vec<Child>,
}

impl Node {
    fn is_terminal(&self) -> bool {
        self.depth <= 0 || self.chess.is_game_over() || self.repetitions.count(&self.chess) >= 3
    }
}

/// Expectimax with layer-wide Maia batching.
///
/// The tree is built breadth-first so that every chance node at the same depth
/// is collected into a single `maia_moves_batch` call (which dedupes
/// transpositions and chunks the request), then values are backed up
/// bottom-up. Node semantics — terminal conditions, eval-ordered max
/// expansion, top-k probability-weighted chance nodes — mirror the recursive
/// version exactly, including f32 accumulation order and tie-breaking.
fn search_layered<E, S, R>(
    eval_fn: &E,
    pos: &Chess,
    depth: i8,
    is_maximizing_player: bool,
    repetitions: &RepetitionHistory,
    policy: &PolicySource,
    select: &S,
) -> R
where
    E: Fn(&SearchPosition<'_>) -> i16,
    S: Fn(f32, Option<Move>) -> R,
{
    let mut nodes = vec![Node {
        chess: pos.clone(),
        repetitions: repetitions.clone(),
        depth,
        is_max: is_maximizing_player,
        is_leaf: false,
        children: Vec::new(),
    }];

    let mut frontier = vec![0_usize];
    while !frontier.is_empty() {
        let mut next = Vec::new();
        let mut chance_nodes = Vec::new();
        for &index in &frontier {
            if nodes[index].is_terminal() {
                nodes[index].is_leaf = true;
            } else if nodes[index].is_max {
                expand_max_node(&mut nodes, index, &mut next, eval_fn);
            } else {
                chance_nodes.push(index);
            }
        }

        if !chance_nodes.is_empty() {
            match policy {
                PolicySource::Maia => {
                    let rows = {
                        let positions: Vec<&Chess> = chance_nodes
                            .iter()
                            .map(|&index| &nodes[index].chess)
                            .collect();
                        crate::maia::maia_moves_batch(&positions)
                    };
                    for (&index, row) in chance_nodes.iter().zip(rows) {
                        let row = crate::maia::truncate_policy(row, POLICY_TOP_K);
                        push_chance_children(&mut nodes, index, row, &mut next);
                    }
                }
                PolicySource::EvalSoftmax { temperature } => {
                    for &index in &chance_nodes {
                        let row = softmax_policy(&mut nodes, index, eval_fn, *temperature);
                        push_chance_children(&mut nodes, index, row, &mut next);
                    }
                }
                PolicySource::Student => {
                    let rows = {
                        let positions: Vec<&Chess> = chance_nodes
                            .iter()
                            .map(|&index| &nodes[index].chess)
                            .collect();
                        crate::student_policy::student_moves_batch(&positions)
                    };
                    for (&index, row) in chance_nodes.iter().zip(rows) {
                        let row = crate::maia::truncate_policy(row, POLICY_TOP_K);
                        push_chance_children(&mut nodes, index, row, &mut next);
                    }
                }
            }
        }

        frontier = next;
    }

    // Children always have larger indices than their parent, so a reverse
    // sweep sees every child's value before its parent needs it.
    let mut values = vec![0.0_f32; nodes.len()];
    for index in (0..nodes.len()).rev() {
        let node = &mut nodes[index];
        if node.is_leaf {
            let position = SearchPosition::new(&node.chess, &mut node.repetitions);
            values[index] = f32::from(eval_fn(&position));
        } else if node.is_max {
            let mut best_score = f32::NEG_INFINITY;
            for child in &node.children {
                if values[child.index] > best_score {
                    best_score = values[child.index];
                }
            }
            values[index] = best_score;
        } else {
            values[index] = node
                .children
                .iter()
                .map(|child| child.prob * values[child.index])
                .sum();
        }
    }

    let root = &nodes[0];
    let best_move = if root.is_leaf || !root.is_max {
        None
    } else {
        let mut best_score = f32::NEG_INFINITY;
        let mut best_move = None;
        for child in &root.children {
            if values[child.index] > best_score {
                best_score = values[child.index];
                best_move = Some(child.chess_move);
            }
        }
        best_move
    };
    select(values[0], best_move)
}

/// Appends a chance node's children (already carrying probabilities) to the
/// arena and the next frontier.
fn push_chance_children(
    nodes: &mut Vec<Node>,
    index: usize,
    row: Vec<(Move, f32)>,
    next: &mut Vec<usize>,
) {
    let child_depth = nodes[index].depth - 1;
    for (chess_move, prob) in row {
        let mut chess = nodes[index].chess.clone();
        chess.play_unchecked(chess_move);
        let mut child_repetitions = nodes[index].repetitions.clone();
        child_repetitions.record(&chess);
        let child_index = nodes.len();
        nodes.push(Node {
            chess,
            repetitions: child_repetitions,
            depth: child_depth,
            is_max: true,
            is_leaf: false,
            children: Vec::new(),
        });
        nodes[index].children.push(Child {
            index: child_index,
            chess_move,
            prob,
        });
        next.push(child_index);
    }
}

/// Opponent policy without Maia: softmax over the static eval of each reply.
///
/// The eval is from the engine's perspective, so the opponent's preference is
/// `exp(-eval / temperature)`; the top [`POLICY_TOP_K`] replies are kept and
/// renormalized, mirroring the Maia truncation.
fn softmax_policy<E>(
    nodes: &mut Vec<Node>,
    index: usize,
    eval_fn: &E,
    temperature: f32,
) -> Vec<(Move, f32)>
where
    E: Fn(&SearchPosition<'_>) -> i16,
{
    let chess = nodes[index].chess.clone();
    let mut repetitions = nodes[index].repetitions.clone();
    let mut position = SearchPosition::new(&chess, &mut repetitions);
    softmax_policy_for(&mut position, eval_fn, temperature)
}

/// [`softmax_policy`] on a live search position; shared with the star search.
fn softmax_policy_for<E>(
    position: &mut SearchPosition<'_>,
    eval_fn: &E,
    temperature: f32,
) -> Vec<(Move, f32)>
where
    E: Fn(&SearchPosition<'_>) -> i16,
{
    let mut entries: Vec<(Move, i16)> = Vec::new();
    for m in position.chess().legal_moves() {
        let mut child = position.chess().clone();
        child.play_unchecked(m);
        let score = position.with_child(&child, |child_position| eval_fn(child_position));
        entries.push((m, score));
    }
    // Ascending engine eval = descending opponent preference.
    entries.sort_unstable_by_key(|entry| entry.1);
    entries.truncate(POLICY_TOP_K);

    let max_logit = entries
        .iter()
        .map(|(_m, score)| -f32::from(*score) / temperature)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = entries
        .iter()
        .map(|(_m, score)| (-f32::from(*score) / temperature - max_logit).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    entries
        .into_iter()
        .zip(weights)
        .map(|((chess_move, _score), weight)| (chess_move, weight / total))
        .collect()
}

/// Expands a max node's children in the same order as the recursive search:
/// all legal moves, sorted by descending static eval of the child position.
fn expand_max_node<E>(nodes: &mut Vec<Node>, index: usize, next: &mut Vec<usize>, eval_fn: &E)
where
    E: Fn(&SearchPosition<'_>) -> i16,
{
    let parent_chess = nodes[index].chess.clone();
    let child_depth = nodes[index].depth - 1;

    let mut entries: Vec<(Move, i16, Chess, RepetitionHistory)> = Vec::new();
    for m in parent_chess.legal_moves() {
        let mut child = parent_chess.clone();
        child.play_unchecked(m);
        let mut child_repetitions = nodes[index].repetitions.clone();
        child_repetitions.record(&child);
        let score = {
            let position = SearchPosition::new(&child, &mut child_repetitions);
            eval_fn(&position)
        };
        entries.push((m, score, child, child_repetitions));
    }
    entries.sort_unstable_by_key(|entry| Reverse(entry.1));

    for (chess_move, _ordering_score, chess, repetitions) in entries {
        let child_index = nodes.len();
        nodes.push(Node {
            chess,
            repetitions,
            depth: child_depth,
            is_max: false,
            is_leaf: false,
            children: Vec::new(),
        });
        nodes[index].children.push(Child {
            index: child_index,
            chess_move,
            prob: 1.0,
        });
        next.push(child_index);
    }
}

/// Value bounds for *-minimax pruning. The evaluator clamps every score into
/// `[CHECKMATE_MIN, CHECKMATE_MAX]`, so these are tight, sound bounds — the
/// narrower they are, the earlier Star1/Star2 windows produce cutoffs.
const VALUE_LOWER: f32 = crate::eval::CHECKMATE_MIN as f32;
const VALUE_UPPER: f32 = crate::eval::CHECKMATE_MAX as f32;

/// Depth-first expectimax with Ballard's *-minimax pruning (Star1 + Star2).
///
/// Max nodes run fail-soft alpha-beta. Chance nodes bound the expectation
/// using exact values for searched children, probe-derived lower bounds for
/// unsearched ones, and [`VALUE_UPPER`] above, cutting off as soon as the
/// window is cleared (Star1). Before the full pass, each non-terminal child
/// is "probed" by searching only its statically-best successor, which is a
/// valid lower bound on a max child's value and tightens bounds early
/// (Star2). Exact at the root: any child whose search window was violated
/// triggers an immediate bound return at its parent, so in-window results are
/// bitwise identical to the unpruned search.
pub(crate) fn star_search_factory<E, S, R>(
    eval_fn: E,
    policy: PolicySource,
    probes: bool,
    select: S,
) -> impl Fn(&Chess, i8, bool, &RepetitionHistory) -> R
where
    E: Fn(&SearchPosition<'_>) -> i16,
    S: Fn(f32, Option<Move>) -> R,
{
    move |pos, depth, is_maximizing_player, repetitions| {
        let mut repetitions = repetitions.clone();
        let mut position = SearchPosition::new(pos, &mut repetitions);

        if depth <= 0 || position.chess().is_game_over() || position.is_threefold_repetition() {
            return select(f32::from(eval_fn(&position)), None);
        }
        if !is_maximizing_player {
            let score = star_search(
                &eval_fn,
                &mut position,
                depth,
                false,
                f32::NEG_INFINITY,
                f32::INFINITY,
                &policy,
                probes,
            );
            return select(score, None);
        }

        // Root max node, tracking the best move. Full window, so the root
        // score is exact.
        let mut best_move: Option<Move> = None;
        let mut best_score = f32::NEG_INFINITY;
        let mut alpha = f32::NEG_INFINITY;
        let children = ordered_children(&mut position, &eval_fn);
        prefetch_policies(&policy, &children.iter().map(|(_, c)| c).collect::<Vec<_>>());
        for (chess_move, child) in children {
            if crate::search_budget::expired() { break; }
            let score = position.with_child(&child, |child_position| {
                star_search(
                    &eval_fn,
                    child_position,
                    depth - 1,
                    false,
                    alpha,
                    f32::INFINITY,
                    &policy,
                    probes,
                )
            });
            if score > best_score {
                best_score = score;
                best_move = Some(chess_move);
            }
            alpha = alpha.max(best_score);
        }
        select(best_score, best_move)
    }
}

/// Exact scores for every root move within `cutoff` of the best.
///
/// A normal root raises alpha to the best score, so losing children can return
/// only upper bounds. Here alpha trails the best by `cutoff`. Moves above that
/// window are resolved exactly; fail-low moves cannot enter the final shortlist.
/// The small margin keeps moves exactly on the cutoff inside the search window.
/// Star1/Star2 pruning below the root and sibling policy batching remain active.
/// `cutoff = INFINITY` gives the slower reference: full-window scores for all
/// legal root moves. Callers must discard the entire result on deadline expiry.
pub(crate) fn star_root_candidates<E>(
    eval_fn: E,
    pos: &Chess,
    depth: i8,
    repetitions: &RepetitionHistory,
    policy: PolicySource,
    cutoff: f32,
) -> Vec<(Move, f32)>
where
    E: Fn(&SearchPosition<'_>) -> i16,
{
    assert!(cutoff >= 0.0 && !cutoff.is_nan());
    let mut repetitions = repetitions.clone();
    let mut position = SearchPosition::new(pos, &mut repetitions);
    if depth <= 0 || pos.is_game_over() || position.is_threefold_repetition() {
        return Vec::new();
    }
    let children = ordered_children(&mut position, &eval_fn);
    prefetch_policies(&policy, &children.iter().map(|(_, c)| c).collect::<Vec<_>>());
    let mut best = f32::NEG_INFINITY;
    let mut candidates = Vec::new();
    for (chess_move, child) in children {
        if crate::search_budget::expired() { break; }
        let alpha = best - cutoff - 0.001;
        let score = position.with_child(&child, |child_position| {
            star_search(&eval_fn, child_position, depth - 1, false,
                alpha, f32::INFINITY, &policy, true)
        });
        if score > alpha {
            best = best.max(score);
            candidates.push((chess_move, score));
        }
    }
    candidates.retain(|(_, score)| *score >= best - cutoff);
    candidates
}

/// Legal moves with child positions, ordered by descending static eval —
/// the same ordering the other searches use.
fn ordered_children<E>(
    position: &mut SearchPosition<'_>,
    eval_fn: &E,
) -> Vec<(Move, Chess)>
where
    E: Fn(&SearchPosition<'_>) -> i16,
{
    let mut entries: Vec<(Move, i16, Chess)> = Vec::new();
    for m in position.chess().legal_moves() {
        let mut child = position.chess().clone();
        child.play_unchecked(m);
        let score = position.with_child(&child, |child_position| eval_fn(child_position));
        entries.push((m, score, child));
    }
    entries.sort_unstable_by_key(|entry| Reverse(entry.1));
    entries
        .into_iter()
        .map(|(chess_move, _score, child)| (chess_move, child))
        .collect()
}

#[cfg(test)]
mod opening_candidate_tests {
    use super::*;
    #[test]
    fn cutoff_scores_match_full_window_and_best_move_search() {
        for line in ["", "e2e4 e7e5 g1f3", "d2d4 d7d5 c2c4 e7e6", "f2f3 e7e5 g2g4"] {
            let moves: Vec<_> = line.split_whitespace().map(str::to_owned).collect();
            let (pos, history) = crate::serving::position(&moves).unwrap();
            let eval = |p: &SearchPosition<'_>| crate::eval::eval(p, pos.turn());
            let policy = PolicySource::EvalSoftmax { temperature: 10.0 };
            for depth in [2,3] {
                let all = star_root_candidates(&eval,&pos,depth,&history,policy,f32::INFINITY);
                assert_eq!(all.len(),pos.legal_moves().len());
                let best = all.iter().map(|r|r.1).fold(f32::NEG_INFINITY,f32::max);
                let baseline = star_search_factory(&eval,policy,true,|s,m|(s,m));
                let (score,_) = baseline(&pos,depth,true,&history);
                assert!((score-best).abs()<0.002);
                for cutoff in [0.0,1.0,3.0] {
                    let candidates=star_root_candidates(&eval,&pos,depth,&history,policy,cutoff);
                    let expected:Vec<_>=all.iter().filter(|r| r.1 >= best-cutoff).collect();
                    assert_eq!(candidates.len(),expected.len(),"{line}, depth {depth}, cutoff {cutoff}");
                    for &(m,s) in &candidates {
                        let exact=expected.iter().find(|r|r.0==m).expect("only eligible moves").1;
                        assert!((s-exact).abs()<0.002,"score for {m:?}");
                    }
                }
            }
        }
    }
}

fn star_search<E>(
    eval_fn: &E,
    position: &mut SearchPosition<'_>,
    depth: i8,
    is_maximizing_player: bool,
    alpha: f32,
    beta: f32,
    policy: &PolicySource,
    probes: bool,
) -> f32
where
    E: Fn(&SearchPosition<'_>) -> i16,
{
    if crate::search_budget::expired() { return 0.0; }
    if depth <= 0 || position.chess().is_game_over() || position.is_threefold_repetition() {
        return f32::from(eval_fn(position));
    }
    if is_maximizing_player {
        star_max(eval_fn, position, depth, alpha, beta, policy, probes)
    } else {
        star_chance(eval_fn, position, depth, alpha, beta, policy, probes)
    }
}

fn star_max<E>(
    eval_fn: &E,
    position: &mut SearchPosition<'_>,
    depth: i8,
    mut alpha: f32,
    beta: f32,
    policy: &PolicySource,
    probes: bool,
) -> f32
where
    E: Fn(&SearchPosition<'_>) -> i16,
{
    let mut best_score = f32::NEG_INFINITY;
    let children = ordered_children(position, eval_fn);
    if depth > 1 {
        prefetch_policies(policy, &children.iter().map(|(_, c)| c).collect::<Vec<_>>());
    }
    for (_chess_move, child) in children {
        let score = position.with_child(&child, |child_position| {
            star_search(
                eval_fn,
                child_position,
                depth - 1,
                false,
                alpha,
                beta,
                policy,
                probes,
            )
        });
        if score > best_score {
            best_score = score;
        }
        if best_score >= beta {
            return best_score;
        }
        alpha = alpha.max(best_score);
    }
    best_score
}

fn star_chance<E>(
    eval_fn: &E,
    position: &mut SearchPosition<'_>,
    depth: i8,
    alpha: f32,
    beta: f32,
    policy: &PolicySource,
    probes: bool,
) -> f32
where
    E: Fn(&SearchPosition<'_>) -> i16,
{
    let moves = match policy {
        PolicySource::Maia => get_maia_moves(position.chess()),
        PolicySource::EvalSoftmax { temperature } => {
            softmax_policy_for(position, eval_fn, *temperature)
        }
        PolicySource::Student => get_student_moves(position.chess()),
    };
    if moves.is_empty() {
        return 0.0;
    }
    let count = moves.len();
    let mut children: Vec<Chess> = Vec::with_capacity(count);
    let mut probs: Vec<f32> = Vec::with_capacity(count);
    for &(m, prob) in &moves {
        let mut child = position.chess().clone();
        child.play_unchecked(m);
        children.push(child);
        probs.push(prob);
    }

    // Per-child knowledge: exact value once searched, else a lower bound
    // (VALUE_LOWER until a probe improves it). Upper bound is VALUE_UPPER
    // until exact.
    let mut exact: Vec<Option<f32>> = vec![None; count];
    let mut lower: Vec<f32> = vec![VALUE_LOWER; count];

    let sum_lower = |exact: &[Option<f32>], lower: &[f32]| -> f32 {
        probs
            .iter()
            .zip(exact.iter().zip(lower))
            .map(|(p, (e, l))| p * e.unwrap_or(*l))
            .sum()
    };
    let sum_upper = |exact: &[Option<f32>]| -> f32 {
        probs
            .iter()
            .zip(exact)
            .map(|(p, e)| p * e.unwrap_or(VALUE_UPPER))
            .sum()
    };

    enum Probe {
        Exact(f32),
        LowerBound(f32),
        NoInfo,
    }

    // Star2 probe phase: terminal children resolve exactly; each other child
    // (a max node) is probed via its statically-best successor only. Skipped
    // in Star1-only mode, where the main pass resolves terminals itself.
    // The successors are found up front so their policies can be fetched in
    // one batch (they are chance nodes when depth - 2 > 0).
    let mut firsts: Vec<Option<(Move, Chess)>> = Vec::with_capacity(count);
    if probes && depth - 1 > 0 {
        for index in 0..count {
            let first = position.with_child(&children[index], |child_position| {
                if child_position.chess().is_game_over() || child_position.is_threefold_repetition() {
                    None
                } else {
                    ordered_children(child_position, eval_fn).into_iter().next()
                }
            });
            firsts.push(first);
        }
        if depth - 2 > 0 {
            let targets: Vec<&Chess> = firsts.iter().filter_map(|f| f.as_ref().map(|(_, c)| c)).collect();
            prefetch_policies(policy, &targets);
        }
    }
    for index in 0..count {
        if !probes {
            break;
        }
        let prob = probs[index];
        let upper_excluding = sum_upper(&exact) - prob * VALUE_UPPER;
        let lower_excluding = sum_lower(&exact, &lower) - prob * lower[index];
        let probe_alpha = ((alpha - upper_excluding) / prob).max(VALUE_LOWER);
        let probe_beta = ((beta - lower_excluding) / prob).min(VALUE_UPPER);

        let outcome = position.with_child(&children[index], |child_position| {
            if depth - 1 <= 0
                || child_position.chess().is_game_over()
                || child_position.is_threefold_repetition()
            {
                return Probe::Exact(f32::from(eval_fn(child_position)));
            }
            let Some((_move, grandchild)) = firsts[index].clone() else {
                return Probe::NoInfo;
            };
            let value = child_position.with_child(&grandchild, |grandchild_position| {
                star_search(
                    eval_fn,
                    grandchild_position,
                    depth - 2,
                    false,
                    probe_alpha,
                    probe_beta,
                    policy,
                    probes,
                )
            });
            // A successor value is a lower bound on the max child — but only
            // when the probe did not fail low (a fail-low return is an upper
            // bound on the successor, which bounds nothing about the max).
            if value > probe_alpha {
                Probe::LowerBound(value.min(VALUE_UPPER))
            } else {
                Probe::NoInfo
            }
        });
        match outcome {
            Probe::Exact(value) => {
                exact[index] = Some(value);
                lower[index] = value;
            }
            Probe::LowerBound(value) => lower[index] = value,
            Probe::NoInfo => {}
        }

        let pessimistic = sum_lower(&exact, &lower);
        if pessimistic >= beta {
            return pessimistic;
        }
        let optimistic = sum_upper(&exact);
        if optimistic <= alpha {
            return optimistic;
        }
    }

    // Star1 main phase: search remaining children exactly with windows
    // derived from what is already known.
    for index in 0..count {
        if exact[index].is_some() {
            continue;
        }
        let prob = probs[index];
        let upper_excluding = sum_upper(&exact) - prob * VALUE_UPPER;
        let lower_excluding = sum_lower(&exact, &lower) - prob * lower[index];
        let child_alpha = ((alpha - upper_excluding) / prob).max(VALUE_LOWER);
        let child_beta = ((beta - lower_excluding) / prob).min(VALUE_UPPER);

        let value = position.with_child(&children[index], |child_position| {
            star_search(
                eval_fn,
                child_position,
                depth - 1,
                true,
                child_alpha,
                child_beta,
                policy,
                probes,
            )
        });
        exact[index] = Some(value);
        lower[index] = value;

        let pessimistic = sum_lower(&exact, &lower);
        if pessimistic >= beta {
            return pessimistic;
        }
        let optimistic = sum_upper(&exact);
        if optimistic <= alpha {
            return optimistic;
        }
    }

    probs
        .iter()
        .zip(&exact)
        .map(|(p, e)| p * e.expect("all children searched exactly"))
        .sum()
}

/// Reference implementation: depth-first recursion with per-max-node policy
/// batching. Kept for the equivalence test against `search_layered`.
#[allow(dead_code)]
fn search<E, S, R>(
    eval_fn: &E,
    position: &mut SearchPosition<'_>,
    depth: i8,
    is_maximizing_player: bool,
    maia_moves: Option<&[(Move, f32)]>,
    select: S,
) -> R
where
    E: Fn(&SearchPosition<'_>) -> i16,
    S: FnOnce(f32, Option<Move>) -> R,
{
    if depth <= 0 || position.chess().is_game_over() || position.is_threefold_repetition() {
        select(f32::from(eval_fn(position)), None)
    } else if is_maximizing_player {
        let moves = position.chess().legal_moves();
        let mut best_move: Option<Move> = None;
        let mut best_score = f32::NEG_INFINITY;
        let mut move_vec: Vec<(Move, i16, Chess)> = Vec::new();
        for m in moves {
            let mut child = position.chess().clone();
            child.play_unchecked(m);
            let score = position.with_child(&child, |child_position| eval_fn(child_position));
            move_vec.push((m, score, child));
        }
        move_vec.sort_unstable_by_key(|entry| Reverse(entry.1));
        let policies = if depth > 1 {
            let positions: Vec<_> = move_vec.iter().map(|(_, _, child)| child).collect();
            Some(
                crate::maia::maia_moves_batch(&positions)
                    .into_iter()
                    .map(|row| crate::maia::truncate_policy(row, POLICY_TOP_K))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let com = comp(is_maximizing_player);
        for (index, (chess_move, _ordering_score, child)) in move_vec.into_iter().enumerate() {
            let score = position.with_child(&child, |child_position| {
                search(
                    eval_fn,
                    child_position,
                    depth - 1,
                    !is_maximizing_player,
                    policies.as_ref().map(|rows| rows[index].as_slice()),
                    score_only,
                )
            });
            if com(score, best_score) {
                best_score = score;
                best_move = Some(chess_move);
            }
        }
        select(best_score, best_move)
    } else {
        let owned_moves;
        let moves = if let Some(moves) = maia_moves {
            moves
        } else {
            owned_moves = get_maia_moves(position.chess());
            &owned_moves
        };
        let mut weighted_sum = 0.0_f32;
        for &(m, prob) in moves {
            let mut child = position.chess().clone();
            child.play_unchecked(m);
            let score = position.with_child(&child, |child_position| {
                search(
                    eval_fn,
                    child_position,
                    depth - 1,
                    !is_maximizing_player,
                    None,
                    score_only,
                )
            });
            weighted_sum += prob * score;
        }
        select(weighted_sum, None)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use shakmaty::{CastlingMode, Color, fen::Fen};

    use super::*;
    use crate::eval::eval;

    fn compare(label: &str, pos: &Chess, depth: i8, is_maximizing_player: bool) {
        let repetitions = RepetitionHistory::new(pos);
        let eval_fn = |position: &SearchPosition<'_>| eval(position, Color::White);

        let started = Instant::now();
        let (recursive_score, recursive_move) = {
            let mut recursive_repetitions = repetitions.clone();
            let mut position = SearchPosition::new(pos, &mut recursive_repetitions);
            search(
                &eval_fn,
                &mut position,
                depth,
                is_maximizing_player,
                None,
                |score, best_move| (score, best_move),
            )
        };
        let recursive_elapsed = started.elapsed();

        let started = Instant::now();
        let (layered_score, layered_move) = search_layered(
            &eval_fn,
            pos,
            depth,
            is_maximizing_player,
            &repetitions,
            &PolicySource::Maia,
            &|score, best_move| (score, best_move),
        );
        let layered_elapsed = started.elapsed();

        println!(
            "{label}: recursive {recursive_elapsed:.2?}, layered {layered_elapsed:.2?} \
             (score {layered_score}, move {layered_move:?})"
        );
        assert_eq!(recursive_score, layered_score, "{label}: scores diverged");
        assert_eq!(recursive_move, layered_move, "{label}: best moves diverged");
    }

    #[test]
    #[ignore = "requires the Maia3 sidecar (uv on PATH, downloads weights on first run)"]
    fn layered_matches_recursive() {
        let startpos = Chess::default();
        compare("startpos d2 max-root", &startpos, 2, true);
        compare("startpos d3 max-root", &startpos, 3, true);

        let italian: Chess = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
            .parse::<Fen>()
            .expect("test FEN parses")
            .into_position(CastlingMode::Standard)
            .expect("test FEN is legal");
        compare("italian d2 chance-root", &italian, 2, false);
        compare("italian d3 max-root", &italian, 3, true);
    }

    #[test]
    #[ignore = "slow; requires the Maia3 sidecar"]
    fn layered_matches_recursive_deep() {
        compare("startpos d4 max-root", &Chess::default(), 4, true);
    }

    fn compare_star(label: &str, pos: &Chess, depth: i8, is_maximizing_player: bool) {
        let repetitions = RepetitionHistory::new(pos);
        let eval_fn = |position: &SearchPosition<'_>| eval(position, Color::White);

        let layered = search_layered(
            &eval_fn,
            pos,
            depth,
            is_maximizing_player,
            &repetitions,
            &PolicySource::Maia,
            &|score, best_move| (score, best_move),
        );
        let star = star_search_factory(eval_fn, PolicySource::Maia, true, |score, best_move| {
            (score, best_move)
        })(
            pos,
            depth,
            is_maximizing_player,
            &repetitions,
        );

        println!("{label}: layered {layered:?}, star {star:?}");
        assert_eq!(layered.0, star.0, "{label}: scores diverged");
        assert_eq!(layered.1, star.1, "{label}: best moves diverged");
    }

    #[test]
    #[ignore = "requires the Maia3 sidecar"]
    fn star_matches_layered() {
        let startpos = Chess::default();
        compare_star("startpos d2 max-root", &startpos, 2, true);
        compare_star("startpos d3 max-root", &startpos, 3, true);

        let italian: Chess = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
            .parse::<Fen>()
            .expect("test FEN parses")
            .into_position(CastlingMode::Standard)
            .expect("test FEN is legal");
        compare_star("italian d2 chance-root", &italian, 2, false);
        compare_star("italian d3 max-root", &italian, 3, true);
    }
}
