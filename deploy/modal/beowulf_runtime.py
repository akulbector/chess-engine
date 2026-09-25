"""Isolated native TrappyBeowulf process per request; no GPU or model weights."""
import os
import re
import selectors
import subprocess
import tempfile
import time

import chess

MAX_DEPTH = 5
SOURCE_REVISION = '977f4ff32eca4821c0cfb7c263b330aeb8f667d0'


def validate(body):
    if not isinstance(body, dict):
        raise ValueError('Invalid request')
    moves = body.get('moves')
    budget = body.get('budget_ms', 5000)
    if not isinstance(moves, list) or len(moves) > 600:
        raise ValueError('Invalid move history')
    if type(budget) is not int or not 1000 <= budget <= 10000:
        raise ValueError('Move budget must be 1000–10000 milliseconds')
    initial_fen = body.get('initial_fen', chess.STARTING_FEN)
    if not isinstance(initial_fen, str) or len(initial_fen) > 200 or len(initial_fen.split()) != 6:
        raise ValueError('Invalid starting FEN')
    board = chess.Board(initial_fen)
    if not board.is_valid():
        raise ValueError('Illegal starting position')
    for uci in moves:
        if not isinstance(uci, str) or not re.fullmatch(r'[a-h][1-8][a-h][1-8][qrbn]?', uci):
            raise ValueError('Invalid move history')
        board.push_uci(uci)
    if board.is_game_over() or board.is_repetition(3) or board.is_fifty_moves():
        raise ValueError('The game is already over')
    return board, moves, budget


def choose(body, binary='/opt/beowulf/beowulf'):
    board, moves, budget = validate(body)
    started = time.monotonic()
    # A fresh process and scratch directory prevent state/logs crossing games.
    with tempfile.TemporaryDirectory(prefix='beowulf-') as directory:
        process = subprocess.Popen(
            [binary, 'hash14', 'book=/nonexistent', 'person=/nonexistent', 'tbloc=/nonexistent'],
            cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, bufsize=0,
        )
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        buffer = b''
        info = None
        ready = False
        position_verified = False
        # Search starts only after a synchronization response confirms that all
        # historical moves were consumed; do not close stdin during search.
        initial = chess.Board(body['initial_fen']).fen() if 'initial_fen' in body else None
        setup = [f'setboard {initial}'] if initial else []
        clock = [f'qkhalfmoves {board.halfmove_clock}'] if initial else []
        commands = ['uci', 'force', 'sd 2', f'qktime {budget}', *setup, *moves, *clock, 'fen', 'isready']
        try:
            process.stdin.write(('\n'.join(commands) + '\n').encode())
            deadline = started + budget / 1000 + 5
            while time.monotonic() < deadline:
                events = selector.select(max(0, min(0.25, deadline - time.monotonic())))
                if not events:
                    continue
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError(f'Beowulf exited before returning a move ({process.poll()})')
                buffer += chunk
                if len(buffer) > 1_000_000:
                    raise RuntimeError('Oversized engine output')
                while b'\n' in buffer:
                    raw, buffer = buffer.split(b'\n', 1)
                    line = raw.decode(errors='replace').strip()
                    if line.startswith('FEN is : '):
                        try:
                            actual = chess.Board(line.removeprefix('FEN is : ') + ' 0 1')
                        except ValueError as exc:
                            raise RuntimeError('Invalid engine position') from exc
                        if actual.fen().split()[:4] != board.fen().split()[:4]:
                            raise RuntimeError('Engine did not reconstruct the requested position')
                        position_verified = True
                    elif line == 'readyok' and not ready:
                        if not position_verified:
                            raise RuntimeError('Engine did not acknowledge the position')
                        ready = True
                        process.stdin.write(b'go\n')
                    elif line.startswith('qkinfo '):
                        match = re.fullmatch(r'qkinfo depth (\d+) traps (\d+) search_ms (\d+) limited ([01])', line)
                        if not match:
                            raise RuntimeError('Invalid search metadata')
                        info = tuple(map(int, match.groups()))
                    elif line.startswith('bestmove '):
                        uci = line.split()[1]
                        if info is None or not 2 <= info[0] <= MAX_DEPTH:
                            raise RuntimeError('Missing completed search iteration')
                        try:
                            move = chess.Move.from_uci(uci)
                        except ValueError as exc:
                            raise RuntimeError('Invalid engine move') from exc
                        if move not in board.legal_moves:
                            raise RuntimeError('Illegal engine move')
                        return {
                            'move': uci, 'engine': 'beowulf', 'depth': info[0],
                            'requested_depth': MAX_DEPTH, 'budget_ms': budget,
                            'budget_exhausted': bool(info[3]) and info[0] < MAX_DEPTH,
                            'trap_search_completed': info[0] == MAX_DEPTH,
                            'elapsed_ms': round((time.monotonic() - started) * 1000),
                            'source_revision': SOURCE_REVISION,
                        }
            raise RuntimeError('Beowulf exceeded its response deadline')
        finally:
            selector.close()
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()
