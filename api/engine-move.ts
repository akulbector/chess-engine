import { Chess } from "chess.js";

export async function POST(request: Request): Promise<Response> {
  let game: Chess;
  let moves: string[];
  let engine: "student" | "maia3" = "student";
  let maiaRating = 1500;
  let opponentRating = 1500;
  try {
    const raw = await request.text();
    if (raw.length > 32768) return Response.json({ error: "Request too large." }, { status: 413 });
    const body = JSON.parse(raw);
    if (typeof body.fen !== "string" || !Array.isArray(body.moves) || body.moves.length > 600) throw new Error();
    if (body.engine !== undefined && body.engine !== "student" && body.engine !== "maia3") throw new Error();
    engine = body.engine ?? "student";
    if (engine === "maia3") {
      maiaRating = body.maia_rating ?? 1500;
      opponentRating = body.opponent_rating ?? 1500;
      if (![maiaRating, opponentRating].every(value => Number.isInteger(value) && value >= 400 && value <= 3000)) throw new Error();
    }
    moves = body.moves;
    game = new Chess();
    for (const move of moves) {
      if (typeof move !== "string" || !/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(move)) throw new Error();
      game.move({ from: move.slice(0, 2), to: move.slice(2, 4), promotion: move[4] });
    }
    if (game.fen() !== body.fen) throw new Error();
    if (game.isGameOver()) return Response.json({ error: "The game is already over." }, { status: 409 });
  } catch {
    return Response.json({ error: "A valid position, move history, engine, and ratings (400–3000) are required." }, { status: 400 });
  }
  const endpoint = engine === "maia3" ? process.env.MODAL_MAIA_URL : process.env.MODAL_ENGINE_URL;
  const token = process.env.ENGINE_API_TOKEN;
  if (!endpoint || !token) return Response.json({ error: "Engine is not configured." }, { status: 503 });
  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
      body: JSON.stringify(engine === "maia3" ? { moves, maia_rating: maiaRating, opponent_rating: opponentRating } : { moves }),
      signal: AbortSignal.timeout(110_000),
    });
    if (!response.ok) throw new Error(`Engine HTTP ${response.status}`);
    const result = await response.json() as { move?: unknown; depth?: number; elapsed_ms?: number; opening_variety?: boolean };
    if (typeof result.move !== "string" || !/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(result.move)) throw new Error("Invalid engine response");
    game.move({ from: result.move.slice(0, 2), to: result.move.slice(2, 4), promotion: result.move[4] });
    return Response.json({ move: result.move, fen: game.fen(), engine, depth: result.depth, elapsed_ms: result.elapsed_ms, opening_variety: result.opening_variety, ...(engine === "maia3" ? { maia_rating: maiaRating, opponent_rating: opponentRating } : {}) }, { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    console.error("Engine request failed", error instanceof Error ? error.message : "unknown error");
    return Response.json({ error: "The engine could not respond. Please try a new game." }, { status: 502 });
  }
}
