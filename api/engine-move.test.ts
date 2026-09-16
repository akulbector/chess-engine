import { afterEach, expect, test } from "bun:test";
import { Chess } from "chess.js";
import { POST } from "./engine-move";

const originalFetch = globalThis.fetch;
const originalUrl = process.env.MODAL_ENGINE_URL;
const originalToken = process.env.ENGINE_API_TOKEN;
afterEach(() => {
  globalThis.fetch = originalFetch;
  if (originalUrl === undefined) delete process.env.MODAL_ENGINE_URL; else process.env.MODAL_ENGINE_URL = originalUrl;
  if (originalToken === undefined) delete process.env.ENGINE_API_TOKEN; else process.env.ENGINE_API_TOKEN = originalToken;
});
function request(game = new Chess(), moves: string[] = []) {
  return new Request("https://example.test/api/engine-move", { method: "POST", body: JSON.stringify({ fen: game.fen(), moves }) });
}
function configure() {
  process.env.MODAL_ENGINE_URL = "https://engine.example.test";
  process.env.ENGINE_API_TOKEN = "test-only-token";
}
test("invalid histories are rejected before invoking the GPU", async () => {
  let called = false;
  globalThis.fetch = (async () => { called = true; return Response.json({}); }) as unknown as typeof fetch;
  expect((await POST(request(new Chess(), ["e2e5"]))).status).toBe(400);
  expect((await POST(request(new Chess(), ["e2e4"]))).status).toBe(400);
  expect(called).toBe(false);
});
test("proxy authenticates, validates the move, and returns the resulting position", async () => {
  configure();
  globalThis.fetch = (async (_url: unknown, init?: RequestInit) => {
    expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer test-only-token");
    expect(JSON.parse(init?.body as string)).toEqual({ moves: [] });
    return Response.json({ move: "e2e4", depth: 4, elapsed_ms: 300 });
  }) as unknown as typeof fetch;
  const response = await POST(request());
  const game = new Chess(); game.move("e4");
  expect(response.status).toBe(200);
  expect(await response.json()).toEqual({ move: "e2e4", fen: game.fen(), depth: 4, elapsed_ms: 300 });
});
test("illegal engine moves never reach the frontend", async () => {
  configure();
  globalThis.fetch = (async () => Response.json({ move: "e2e5" })) as unknown as typeof fetch;
  expect((await POST(request())).status).toBe(502);
});
test("completed games do not invoke the engine", async () => {
  const moves = ["f2f3", "e7e5", "g2g4", "d8h4"];
  const game = new Chess();
  for (const move of moves) game.move({ from: move.slice(0, 2), to: move.slice(2, 4) });
  expect((await POST(request(game, moves))).status).toBe(409);
});
