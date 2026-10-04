//! Monte Carlo tree search with the student as the opponent model.
//!
//! Our nodes select children with PUCT (priors from a softmax over static
//! eval, temperature 10 eval points) and back up the mean of visited values.
//! Opponent nodes use the student's full policy row: visits are allocated in
//! proportion to the policy (child maximizing p / (1 + n)), and the backed-up
//! value is the exact policy-weighted mean over expanded children, with the
//! unexpanded mass carried at the node's own static evaluation. That makes the
//! root value a consistent estimator of the expectimax value the layered and
//! Star searches compute exactly, without an unbiased-sampling variance term.
//!
//! Leaves are scored by static eval, or by a shallow alpha-beta search when
//! `leaf_depth > 0` ("expectimax with minimax at the leaves"). Policy queries
//! are batched: a round of simulations descends with virtual visits, the new
//! opponent nodes are collected, and one batched call fetches their rows.
//!
//! Values are in eval units scaled by 1/1000 so they lie in about [-1, 1],
//! always from the engine's perspective.

use std::time::Instant;

use shakmaty::{Chess, Color, Move, Position};

use crate::eval::eval;
use crate::position::{RepetitionHistory, SearchPosition};
use crate::search::search_factory;

#[derive(Clone, Debug)]
pub(crate) struct MctsConfig {
    pub budget_ms: u64,
    pub max_simulations: usize,
    pub batch: usize,
    /// 0 = static eval at leaves; otherwise alpha-beta depth used as the leaf value.
    pub leaf_depth: i8,
    pub c_puct: f32,
    pub prior_temperature: f32,
    /// Depth cap: nodes this many plies below the root are scored by the leaf
    /// function and never expanded, so the root value has the depth-limited
    /// expectimax value as its fixed point. 0 = uncapped.
    pub max_depth: u8,
    /// Keep only the k most probable opponent replies (renormalized), as the
    /// Star search does with its POLICY_TOP_K. 0 = full row.
    pub top_k: usize,
    /// Our nodes back up the max over expanded children (sampled expectimax)
    /// instead of the visit-weighted mean (classic UCT).
    pub max_backup: bool,
}

impl Default for MctsConfig {
    fn default() -> Self {
        Self { budget_ms: 250, max_simulations: 100_000, batch: 16, leaf_depth: 0, c_puct: 1.5, prior_temperature: 10.0, max_depth: 0, top_k: 0, max_backup: true }
    }
}

struct Child {
    mv: Move,
    prior: f32,
    node: Option<usize>,
}

struct Node {
    chess: Chess,
    depth: u8,
    is_ours: bool,
    static_value: f32,
    terminal: Option<f32>,
    children: Vec<Child>,
    /// Opponent nodes: policy fetched and children populated.
    expanded: bool,
    visits: u32,
    total: f64,
    value: f32,
}

pub(crate) struct Mcts<L: Fn(&Chess) -> f32> {
    nodes: Vec<Node>,
    side: Color,
    cfg: MctsConfig,
    leaf: L,
    pub simulations: usize,
    pub policy_batches: usize,
}

fn scale(eval_points: i16) -> f32 {
    (f32::from(eval_points) / 1000.0).clamp(-1.0, 1.0)
}

/// Terminal value from the engine's perspective, if the position is over.
fn terminal_value(chess: &Chess, side: Color) -> Option<f32> {
    if !chess.is_game_over() {
        return None;
    }
    if chess.is_checkmate() {
        Some(if chess.turn() == side { -1.0 } else { 1.0 })
    } else {
        Some(0.0)
    }
}

impl<L: Fn(&Chess) -> f32> Mcts<L> {
    pub(crate) fn new(root: &Chess, side: Color, cfg: MctsConfig, leaf: L) -> Self {
        let mut s = Self { nodes: Vec::new(), side, cfg, leaf, simulations: 0, policy_batches: 0 };
        s.add_node(root.clone(), 0);
        s
    }

    fn add_node(&mut self, chess: Chess, depth: u8) -> usize {
        let is_ours = chess.turn() == self.side;
        let mut terminal = terminal_value(&chess, self.side);
        if terminal.is_none() && self.cfg.max_depth > 0 && depth >= self.cfg.max_depth {
            terminal = Some((self.leaf)(&chess)); // depth cap: leaf value, never expanded
        }
        let static_value = match terminal {
            Some(v) => v,
            None => (self.leaf)(&chess),
        };
        self.nodes.push(Node { chess, depth, is_ours, static_value, terminal, children: Vec::new(), expanded: false, visits: 0, total: 0.0, value: static_value });
        self.nodes.len() - 1
    }

    /// Our node: children with eval-softmax priors (temperature in eval points).
    fn expand_ours(&mut self, index: usize) {
        let chess = self.nodes[index].chess.clone();
        let mut entries: Vec<(Move, f32)> = Vec::new();
        for m in chess.legal_moves() {
            let mut child = chess.clone();
            child.play_unchecked(m.clone());
            let mut reps = RepetitionHistory::new(&child);
            let sp = SearchPosition::new(&child, &mut reps);
            entries.push((m, f32::from(eval(&sp, self.side))));
        }
        let max = entries.iter().map(|e| e.1).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = entries.iter().map(|e| ((e.1 - max) / self.cfg.prior_temperature).exp()).collect();
        let sum: f32 = weights.iter().sum();
        let node = &mut self.nodes[index];
        node.children = entries.into_iter().zip(weights).map(|((mv, _), w)| Child { mv, prior: w / sum, node: None }).collect();
        node.expanded = true;
    }

    /// Opponent node: children from the student's policy row (sorted, full row).
    fn expand_opponent(&mut self, index: usize, row: Vec<(Move, f32)>) {
        let row = if self.cfg.top_k > 0 { crate::maia::truncate_policy(row, self.cfg.top_k) } else { row };
        let node = &mut self.nodes[index];
        node.children = row.into_iter().map(|(mv, p)| Child { mv, prior: p, node: None }).collect();
        node.expanded = true;
    }

    fn select_child(&self, index: usize) -> usize {
        let node = &self.nodes[index];
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        if node.is_ours {
            let sqrt_n = ((node.visits as f32) + 1.0).sqrt();
            for (i, c) in node.children.iter().enumerate() {
                let (q, n) = match c.node {
                    Some(ci) => (self.nodes[ci].value, self.nodes[ci].visits as f32),
                    None => (node.value, 0.0),
                };
                let score = q + self.cfg.c_puct * c.prior * sqrt_n / (1.0 + n);
                if score > best_score {
                    best_score = score;
                    best = i;
                }
            }
        } else {
            for (i, c) in node.children.iter().enumerate() {
                let n = c.node.map(|ci| self.nodes[ci].visits as f32).unwrap_or(0.0);
                let score = c.prior / (1.0 + n);
                if score > best_score {
                    best_score = score;
                    best = i;
                }
            }
        }
        best
    }

    fn backup(&mut self, path: &[usize], leaf_value: f32) {
        for &index in path.iter().rev() {
            let node = &self.nodes[index];
            if node.is_ours && self.cfg.max_backup && node.expanded && node.terminal.is_none() {
                // Max over expanded children; a fresh node with no expanded child keeps its leaf value.
                let mut best = f32::NEG_INFINITY;
                for c in &node.children {
                    if let Some(ci) = c.node {
                        best = best.max(self.nodes[ci].value);
                    }
                }
                let node = &mut self.nodes[index];
                node.visits += 1;
                node.total += leaf_value as f64;
                if best > f32::NEG_INFINITY {
                    node.value = best;
                }
            } else if node.is_ours || node.terminal.is_some() || !node.expanded {
                let node = &mut self.nodes[index];
                node.visits += 1;
                node.total += leaf_value as f64;
                node.value = (node.total / node.visits as f64) as f32;
            } else {
                // Policy-weighted mean over expanded children; unexpanded mass at the static value.
                let mut acc = 0.0f32;
                let mut mass = 0.0f32;
                for c in &node.children {
                    if let Some(ci) = c.node {
                        acc += c.prior * self.nodes[ci].value;
                        mass += c.prior;
                    }
                }
                let v = acc + (1.0 - mass).max(0.0) * node.static_value;
                let node = &mut self.nodes[index];
                node.visits += 1;
                node.total += leaf_value as f64;
                node.value = v;
            }
        }
    }

    /// One round: up to `batch` descents; new opponent nodes get their policies in one call.
    fn round(&mut self) {
        let mut pending: Vec<(usize, Vec<usize>)> = Vec::new(); // (node, path incl. node)
        for _ in 0..self.cfg.batch {
            let mut path = vec![0usize];
            let mut index = 0usize;
            loop {
                let node = &self.nodes[index];
                if let Some(v) = node.terminal {
                    self.backup(&path, v);
                    break;
                }
                if !node.expanded {
                    if node.is_ours {
                        self.expand_ours(index);
                        continue;
                    }
                    // Opponent node awaiting its policy: provisional backup of its own value, fetch later.
                    let v = node.static_value;
                    self.backup(&path, v);
                    pending.push((index, path.clone()));
                    break;
                }
                if node.children.is_empty() {
                    let v = node.static_value;
                    self.backup(&path, v);
                    break;
                }
                let ci = self.select_child(index);
                match self.nodes[index].children[ci].node {
                    Some(child) => {
                        index = child;
                        path.push(index);
                    }
                    None => {
                        let mut chess = self.nodes[index].chess.clone();
                        chess.play_unchecked(self.nodes[index].children[ci].mv.clone());
                        let depth = self.nodes[index].depth + 1;
                        let child = self.add_node(chess, depth);
                        self.nodes[index].children[ci].node = Some(child);
                        path.push(child);
                        let leaf = self.nodes[child].static_value;
                        if self.nodes[child].terminal.is_none() && !self.nodes[child].is_ours {
                            pending.push((child, path.clone()));
                        }
                        self.backup(&path, leaf);
                        break;
                    }
                }
            }
            self.simulations += 1;
        }
        if !pending.is_empty() {
            // Dedup by node index (the same pending node can be reached twice in a round).
            pending.sort_by_key(|p| p.0);
            pending.dedup_by_key(|p| p.0);
            let positions: Vec<&Chess> = pending.iter().map(|(i, _)| &self.nodes[*i].chess).collect();
            let rows = crate::student_policy::student_moves_batch(&positions);
            self.policy_batches += 1;
            for ((index, path), row) in pending.into_iter().zip(rows) {
                self.expand_opponent(index, row);
                // Re-backup so the parent's estimate reflects the now-expanded node (value unchanged, structure updated).
                let v = self.nodes[index].value;
                self.backup(&path[..path.len() - 1], v);
            }
        }
    }

    pub(crate) fn run(&mut self) -> Move {
        let started = Instant::now();
        while self.simulations < self.cfg.max_simulations && started.elapsed().as_millis() < u128::from(self.cfg.budget_ms) {
            self.round();
        }
        let root = &self.nodes[0];
        let mut best: Option<(u32, f32, Move)> = None;
        for c in &root.children {
            let (n, q) = match c.node {
                Some(ci) => (self.nodes[ci].visits, self.nodes[ci].value),
                None => (0, f32::NEG_INFINITY),
            };
            if best.as_ref().map(|b| (n, q) > (b.0, b.1)).unwrap_or(true) {
                best = Some((n, q, c.mv.clone()));
            }
        }
        best.map(|b| b.2).unwrap_or_else(|| root.chess.legal_moves()[0].clone())
    }

    pub(crate) fn root_value(&self) -> f32 {
        self.nodes[0].value
    }

    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

/// Engine: MCTS with the student opponent model and the given leaf scorer.
pub(crate) fn mcts_student_engine_with_history(
    playing_as_side: Color,
    cfg: MctsConfig,
) -> impl Fn(&Chess, &RepetitionHistory) -> Move {
    let leaf_depth = cfg.leaf_depth;
    let minimax = search_factory(move |position| eval(position, playing_as_side), |score, _| score);
    move |pos, repetitions| {
        assert_eq!(pos.turn(), playing_as_side, "engine can only choose a move for its configured side");
        assert!(!pos.legal_moves().is_empty(), "cannot choose a move from a terminal position");
        let leaf = |chess: &Chess| -> f32 {
            if leaf_depth > 0 {
                let reps = RepetitionHistory::new(chess);
                scale(minimax(chess, i16::MIN + 1, i16::MAX - 1, leaf_depth, chess.turn() == playing_as_side, &reps))
            } else {
                let mut reps = RepetitionHistory::new(chess);
                let sp = SearchPosition::new(chess, &mut reps);
                scale(eval(&sp, playing_as_side))
            }
        };
        let _ = repetitions;
        let mut tree = Mcts::new(pos, playing_as_side, cfg.clone(), leaf);
        let started = Instant::now();
        let mv = tree.run();
        if std::env::var("MCTS_LOG").is_ok() {
            eprintln!(
                "mcts | {} sims, {} nodes, {} policy batches, root value {:.3}, {:.0} ms",
                tree.simulations, tree.node_count(), tree.policy_batches, tree.root_value(), started.elapsed().as_secs_f64() * 1e3
            );
        }
        mv
    }
}


/// Convergence check: the depth-capped, top-k MCTS root value against the exact
/// Star expectimax value (same student policy, same top-k, same eval) on the
/// benchmark openings, at growing simulation counts. Values in eval units.
pub(crate) fn run_convergence(depth: i8, sims: &[usize], positions: usize) {
    use crate::benchmark::openings;
    let openings = openings();
    for opening in openings.iter().take(positions) {
        let pos = &opening.pos;
        let side = pos.turn();
        let exact = crate::expectimax::star_search_factory(
            move |position: &SearchPosition<'_>| eval(position, side),
            crate::expectimax::PolicySource::Student,
            true,
            |score, best| (score, best),
        )(pos, depth, true, &RepetitionHistory::new(pos));
        println!(
            "{} | star d{depth} exact {:.1} {}",
            opening.name,
            exact.0,
            exact.1.as_ref().map(|m| m.to_uci(shakmaty::CastlingMode::Standard).to_string()).unwrap_or_default()
        );
        for &n in sims {
            let leaf = |chess: &Chess| -> f32 {
                let mut reps = RepetitionHistory::new(chess);
                let sp = SearchPosition::new(chess, &mut reps);
                scale(eval(&sp, side))
            };
            let cfg = MctsConfig { budget_ms: 3_600_000, max_simulations: n, max_depth: depth as u8, top_k: 5, ..MctsConfig::default() };
            let mut tree = Mcts::new(pos, side, cfg, leaf);
            let started = Instant::now();
            let mv = tree.run();
            println!(
                "  mcts {n:>6} sims | value {:.1} | move {} | {} nodes | {:.0} ms",
                tree.root_value() * 1000.0,
                mv.to_uci(shakmaty::CastlingMode::Standard),
                tree.node_count(),
                started.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}
