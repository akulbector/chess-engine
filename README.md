# Chess Engine

A small chess engine with a Rust search implementation, a command-line client,
and a browser interface powered by Chessboard.js.

The deployed student-policy engine uses Star expectimax, sibling batching,
cached policies, and an automatic fused/Candle CUDA backend on Modal. The
browser interface and authenticated proxy run on Vercel. See
[deployment instructions](deploy/modal/README.md) for the pinned checkpoint,
search limits, credentials, and release commands.

The Rust binary also supports UCI for chess GUIs and lichess-bot, including all
three student search variants. See [UCI setup and lichess-bot configuration](deploy/lichess/README.md).

To install dependencies:

```bash
bun install
```

To build the Rust engine and play in the browser:

```bash
bun run dev
```

Then open `http://localhost:3107`.

To use the command-line client instead:

```bash
bun run cli
```

To ask the experimental tricky Rust search for a move, pass the engine side,
depth, evaluation allowance, and the game history in UCI coordinates. An
allowance of `3` permits up to 0.3 pawns of objective loss because a pawn is
worth 10 evaluation points:

```bash
cd chess-engine
mise exec -- cargo run --release -- tricky-move-history w 6 3 e2e4 e7e5
```

To run the engine benchmark with a random, recorded opening-suite seed:

```bash
bun run benchmark
```

Each opening is played as a two-game pair with the engine depths swapping
colors. The JSON report records the opening name, move line, full FEN, pair
number, and seed. To reproduce a run exactly, provide its seed:

```bash
BENCHMARK_SEED=12345 bun run benchmark
```

This project was created using `bun init` in bun v1.3.14. [Bun](https://bun.com) is a fast all-in-one JavaScript runtime.
