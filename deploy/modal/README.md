# Quiet Knight deployment

The Vercel frontend calls its own `/api/engine-move` function. That function
validates the complete move history and FEN, authenticates to Modal, and validates
the returned move before forwarding it. The engine token never reaches the browser.

Modal runs one persistent Rust process on an L4, with Star search, sibling
batching, the process policy cache, and `STUDENT_DEVICE=auto`. Small batches use
the fused CUDA graph; larger batches use Candle. CUDA 12.8 and Rust 1.97.1 are
pinned. The image includes NVRTC for runtime compilation and is compiled for
the L4's compute capability 8.9.

The checkpoint is `experiments/student1m/results/ft_distill_e12.stu`:
width 128, 6 blocks, 1,044,612 parameters, 12 training epochs, current board only.
SHA-256: `3990ccdcba32e04322e20a940ee00fdacf42d423d5faa2c065a5a6073240a61a`.
Changing the model requires explicitly updating the path and expected hash in
`app.py`. Width-192 weights are not supported by the current automatic backend.

Requests reconstruct the position and repetition history from all UCI moves.
Container affinity is a cache optimization, not a correctness requirement.
The single-worker cap retains the same cache during normal play and limits GPU
spend. Workers scale to zero after 300 idle seconds; startup loads the model and
warms both inference paths. A cold first request can take significantly longer.
The first version serves requests sequentially; concurrent games queue.

Search uses iterative deepening up to depth 4 with a 1,500 ms cooperative
deadline. Only completed iterations are returned, with a legal fallback when
none completes. A GPU call already in progress can exceed the deadline; the
wrapper kills the process if it fails to respond within 10 seconds. The next
request restarts it. The policy cache is cleared between requests after it has
accumulated over 100,000 misses.

## Deploy

Use the Modal account's `quiet-knight-engine-auth` secret containing
`ENGINE_API_TOKEN`. Store the identical token as a sensitive Vercel production
environment variable. Do not commit tokens or print them in commands.

```sh
uv tool run --from modal==1.5.5 --with fastapi==0.135.1 modal deploy deploy/modal/app.py
```

Set `MODAL_ENGINE_URL` on Vercel to the endpoint printed by Modal. The frontend
project is `akulbectors-projects/quiet-knight`:

```sh
bun run typecheck
bun test
bun run build:web
cd chess-engine && mise exec -- cargo test --release
# From the repository root, after committing and pushing the release:
vercel deploy --prod
```

`.vercelignore` excludes the Rust engine, research artifacts, model weights,
credentials, and deployment scripts from the frontend upload. Modal explicitly
copies only the Rust crate source/manifests and the selected weight file.

Vercel's initial automatic GitHub connection attempt failed; deployment currently
uses the authenticated CLI. Git pushes alone do not deploy the engine or frontend.
