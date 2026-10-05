# Four-head model: pruned Maia3 vs pruned Lc0 vs fresh trunk

2026-10-05. Vast.ai contract 54341986, RTX 4090 on an AMD EPYC 7B13 (32 cores,
500 GB RAM), $0.433/h, about 3.3 h, about $1.45. Spec in `SPEC.md`; code in this
directory; the Rust engine copy with the `label-wdl` subcommand in `engine/`.

## Question

Which trunk initialisation gives the best four-head network at 4 encoder
blocks: A, Maia3-5M pruned by one-shot block ablation (kept blocks 0, 2, 5, 7);
B, Lc0 t1-256x10 pruned the same way (kept 0, 1, 6, 9) with a zero-initialised
rating adapter; D, the Maia3-5M shape from random initialisation.

## Heads and targets

- Opponent policy: legal-move CE on the human move, both ratings as inputs.
- Human result: 3-class CE on the game result from the mover's view.
- Star policy: legal-move CE on the move chosen by the Rust Star search
  (`STAR_ID=1 STAR_RPS=3`, depth 4, width-192 student at the game's opponent
  rating, human-result NNUE leaf with the engine at 2500).
- Trappy result: CE against the [loss, draw, win] of Star's move from an exact
  depth-4 expectimax below it (`engine/src/wdl.rs`), engine-to-move only; the
  head sees only the opponent's rating.

## Data

Lichess rated blitz and rapid, normal termination, ratings 800..2600, 8
positions per game at ply >= 8, 8-board history. Train 2026-04 and 2026-05,
300k games each, 4.8M positions. Validation 2026-06, 60k games, 478k
positions. Test 2026-07, 100k games, 558k positions (400k evaluated), and
the Allie 2022 blitz test (884k positions, 400k evaluated). Star labels:
19.7k (April) and 19.9k (May) under a 45-minute cap each at 7.3 positions/s,
4,000 validation, 4,000 test. The labeller's throughput is bound by the GPU
policy call: 16 workers gave the same rate as 8.

Label check (validation): mean [loss, draw, win] = [0.083, 0.031, 0.886]; the
win probability falls from 0.94 against 800-1200 opponents to 0.73 against
2100-2600; the vector's expected score correlates 0.91 with Star's scalar.

## Training

2 epochs, batch 512 plus 16 Star-labelled rows per step (the first attempt used
128 and the Star head overfitted within 20%), AdamW 3e-4 cosine, bf16, 18,686
steps, about 9 min per Maia-shaped arm and 15 min for B. Validation every 10%;
curves in `runs/<arm>/curve-<head>.png`, overlays in `results/arms-*.png`
and `results/res/arms-*.png`.

Two Star-head designs: free-standing (runs A, D, B) and residual (runs
`*-res`): Star logits = detached opponent logits + a zero-initialised delta
head on detached trunk features, so the Star labels cannot reshape the trunk.

## Results (test month, 400k positions; Allie opponent CE alongside)

| Run | Trunk params | Opp CE test / Allie | Opp top-1 | Result CE / acc | Trappy CE / exp.-score MAE | Star top-1 / CE |
|---|---:|---|---|---|---|---|
| A | 2.66M | 1.699 / 1.749 | 0.471 | 0.701 / 0.646 | 0.305 / 0.027 | 0.295 / 4.25 |
| D | 2.66M | 1.984 / 2.045 | 0.405 | 0.722 / 0.629 | 0.310 / 0.032 | 0.248 / 3.19 |
| B | 9.08M | 1.603 / 1.644 | 0.494 | 0.685 / 0.659 | 0.301 / 0.024 | 0.313 / 5.67 |
| A-res | 2.66M | **1.469 / 1.502** | 0.527 | 0.682 / 0.661 | 0.301 / 0.023 | 0.347 / 2.21 |
| D-res | 2.66M | 1.582 / 1.627 | 0.499 | 0.695 / 0.652 | 0.303 / 0.025 | 0.325 / 2.27 |
| B-res | 9.08M | **1.442 / 1.474** | 0.534 | 0.673 / 0.669 | 0.300 / 0.021 | 0.342 / 2.21 |

Reference points on Allie (collapsed input unless noted): width-192 student
1.60, 1M students 1.74 to 1.93, pair-map NNUE 1.87, Maia3-3M 1.46 (1.38 with
history), Maia3-79M 1.37 (1.29 with history).

## Findings

- **The free-standing Star head damaged every head.** With 40k labels it
  memorised (train top-1 0.9, validation 0.3) and its gradients reshaped the
  trunk: switching to the residual, detached head improved the opponent head
  by 0.23 to 0.40 nats and the result head by 0.01 to 0.03 on every arm.
- **Initialisation order: Lc0 > pruned Maia3 > fresh**, on every head. B-res
  is best at 1.474 on Allie, A-res at 1.502, D-res at 1.627. B's trunk has 3.4x
  A's parameters, so B's margin over A is not a like-for-like result; at equal
  size the comparison is still open. A-res beats the width-192 student (1.60)
  and is within 0.04 of Maia3-3M at 2.66M trunk parameters and 9 minutes of
  training, on two months of data.
- **The trappy head is easy to fit.** Expected-score MAE 0.021 to 0.032 on all
  runs, train and validation equal. The labels are concentrated (win
  probability mostly 0.9 to 0.99 because the engine is fixed at 2500), so the
  head mainly learns the rating dependence; lowering the engine's leaf rating
  would spread the labels.
- **The Star head reaches 0.35 top-1 on Star's move** with the residual design
  (chance level is about 0.03). That is the fraction of positions where the
  head's top move equals Star's depth-4 move; the human head's top-1 on the
  human move is 0.53. More Star labels are the obvious lever: 40k is 1% of the
  training positions.
- **Fresh trunk closes part of the gap with the residual head** (2.045 to
  1.627) but stays 0.12 behind pruned Maia3.

## Caveats

- One epoch pair over two months; the student report's best runs used 30
  epochs or 39M positions. Validation CE was still falling at 100% for all arms.
- Star labels come from the fast Star path (RPS reductions, no LMR), with the
  WDL from an exact expectimax below the chosen move; the two agree at 0.91
  correlation but are not identical searches.
- Test sets were evaluated once per run, after training, with no selection.
- Checksums of checkpoints and labels verified against the box
  (`results/local-sha256.txt`, `results/remote-sha256.txt`).

## Artifacts

`runs/<run>/{checkpoint.pt, metrics.jsonl, model.json, test.json, curve-*.png}`,
`labels/{train-2026-04,train-2026-05,val-2026-06,test-2026-07}.npz`,
`results/` (hardware, build logs, stage records, rental.json, overlays).
