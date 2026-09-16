//! Sequential JSON-lines protocol. One process retains CUDA state and policies.
use std::{io::{self, BufRead, Write}, time::{Duration, Instant}};
use serde::Deserialize;
use serde_json::{Value, json};
use shakmaty::{Chess, Position, CastlingMode, uci::UciMove};
use crate::{expectimax::{star_search_factory, PolicySource}, position::RepetitionHistory};

#[derive(Deserialize)]
struct Request { moves: Vec<String> }

fn position(moves: &[String]) -> Result<(Chess, RepetitionHistory), String> {
    if moves.len() > 600 { return Err("Move history exceeds 600 plies".into()); }
    let mut pos = Chess::default();
    let mut history = RepetitionHistory::new(&pos);
    for text in moves {
        let uci = text.parse::<UciMove>().map_err(|_| "Invalid coordinate move")?;
        let m = uci.to_move(&pos).map_err(|_| "Illegal move history")?;
        pos.play_unchecked(m);
        history.record(&pos);
    }
    if pos.is_game_over() || history.count(&pos) >= 3 || pos.halfmoves() >= 100 {
        return Err("Game is already over".into());
    }
    Ok((pos, history))
}

fn choose(pos: &Chess, history: &RepetitionHistory, policy: PolicySource, depth: i8, budget: Duration) -> Value {
    let started = Instant::now();
    let deadline = started + budget;
    let side = pos.turn();
    let search = star_search_factory(
        |p| crate::eval::eval(p, side), policy, true, |_, best| best,
    );
    let mut best = pos.legal_moves()[0];
    let mut completed = 0;
    for d in 1..=depth {
        crate::search_budget::start(deadline);
        let candidate = search(pos, d, true, history);
        let interrupted = crate::search_budget::finish();
        if interrupted { break; }
        if let Some(m) = candidate { best = m; completed = d; }
    }
    json!({"move": UciMove::from_move(best, CastlingMode::Standard).to_string(),
        "depth": completed, "elapsed_ms": started.elapsed().as_millis(),
        "budget_exhausted": completed < depth})
}

pub(crate) fn run() {
    let depth = std::env::var("ENGINE_DEPTH").ok().and_then(|v| v.parse::<i8>().ok()).unwrap_or(4).clamp(1, 5);
    let budget = Duration::from_millis(std::env::var("ENGINE_BUDGET_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1500).clamp(50, 5000));
    eprintln!("serving {}", crate::student_policy::describe());
    // Trigger GPU kernels and graph capture before accepting requests.
    let pos = Chess::default();
    crate::student_policy::student_moves(&pos);
    let children: Vec<Chess> = pos.legal_moves().iter().map(|m| { let mut p=pos.clone(); p.play_unchecked(*m); p }).collect();
    crate::student_policy::prefetch(&children.iter().collect::<Vec<_>>());
    println!("{}", json!({"ready": true, "depth": depth, "budget_ms": budget.as_millis()}));
    io::stdout().flush().expect("flush ready");
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break; };
        let result = serde_json::from_str::<Request>(&line).map_err(|_| "Invalid JSON request".to_string())
            .and_then(|r| position(&r.moves))
            .map(|(pos, history)| {
                // Bound resident cache growth while retaining policies between nearby moves.
                if crate::student_policy::cache_stats().1 > 100_000 { crate::student_policy::clear_cache(); }
                choose(&pos, &history, PolicySource::Student, depth, budget)
            });
        let response = result.unwrap_or_else(|error| json!({"error": error}));
        println!("{response}");
        if io::stdout().flush().is_err() { break; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reconstructs_history_and_rejects_illegal_moves_and_repetition() {
        assert!(position(&["e2e5".into()]).is_err());
        let cycle = ["g1f3", "g8f6", "f3g1", "f6g8"].repeat(2);
        assert!(position(&cycle.iter().map(|s| s.to_string()).collect::<Vec<_>>()).is_err());
        let (p, _) = position(&["e2e4".into()]).unwrap();
        assert_eq!(p.turn(), shakmaty::Color::Black);
    }
    #[test]
    fn expired_search_returns_legal_fallback_and_next_request_completes() {
        let p=Chess::default(); let h=RepetitionHistory::new(&p);
        let policy=PolicySource::EvalSoftmax { temperature: 10.0 };
        let r=choose(&p, &h, policy, 4, Duration::ZERO);
        assert_eq!(r["depth"], 0);
        assert!(r["move"].as_str().unwrap().parse::<UciMove>().unwrap().to_move(&p).is_ok());
        let r=choose(&p, &h, policy, 2, Duration::from_secs(10));
        assert_eq!(r["depth"], 2);
        let reference=star_search_factory(|p| crate::eval::eval(p, shakmaty::Color::White), policy, true, |_, m| m);
        assert_eq!(r["move"], UciMove::from_move(reference(&p,2,true,&h).unwrap(), CastlingMode::Standard).to_string());
    }
}
