# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Maia3 policy only: one inference, real history, explicit rating inputs."""
import time
from collections import deque

import chess
import torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.models import MAIA3Model
from maia3.uci import parse_args, sample_from_logits
from maia3.utils import get_all_possible_moves, mirror_move

MIN_ELO, MAX_ELO = 400, 3000


def validate(body):
    if not isinstance(body, dict):
        raise ValueError('Invalid request')
    moves = body.get('moves')
    if not isinstance(moves, list) or len(moves) > 600:
        raise ValueError('Invalid move history')
    for key in ('maia_rating', 'opponent_rating'):
        value = body.get(key, 1500)
        if type(value) is not int or not MIN_ELO <= value <= MAX_ELO:
            raise ValueError('Ratings must be integers between 400 and 3000')
    initial_fen = body.get('initial_fen', chess.STARTING_FEN)
    if not isinstance(initial_fen, str) or len(initial_fen) > 200 or len(initial_fen.split()) != 6:
        raise ValueError('Invalid starting FEN')
    board = chess.Board(initial_fen)
    if not board.is_valid():
        raise ValueError('Illegal starting position')
    history = deque([tokenize_board(board)], maxlen=8)
    for uci in moves:
        if not isinstance(uci, str) or len(uci) not in (4, 5):
            raise ValueError('Invalid move history')
        board.push_uci(uci)  # Validates legality, including promotions/castling.
        history.append(tokenize_board(board))
    if board.is_game_over() or board.is_repetition(3) or board.is_fifty_moves():
        raise ValueError('The game is already over')
    return board, history


class MaiaPolicy:
    def __init__(self, checkpoint='/models/maia3-5m.pt'):
        torch.set_num_threads(1)
        self.cfg = parse_args(['--model', '5m', '--checkpoint-path', checkpoint,
                               '--device', 'cpu', '--no-use-amp', '--use-uci-history'])
        self.model = MAIA3Model(self.cfg)
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = ckpt.get('model_state_dict', ckpt)
        self.model.load_state_dict({k.replace('smolgen', 'gab'): v for k, v in state.items()}, strict=True)
        self.model.eval()
        self.moves = get_all_possible_moves()
        self.move_indices = {m: i for i, m in enumerate(self.moves)}
        self.choose({'moves': [], 'maia_rating': 1500, 'opponent_rating': 1500})

    @torch.inference_mode()
    def choose(self, body, *, diagnostics=False):
        start = time.perf_counter()
        board, history = validate(body)
        tokens = get_historical_tokens(history, self.cfg, base=0.0, inc=0.0,
                                       clk_left_before=0.0, clk_ponder=0.0).unsqueeze(0)
        self_elo = torch.tensor([body.get('maia_rating', 1500)], dtype=torch.long)
        oppo_elo = torch.tensor([body.get('opponent_rating', 1500)], dtype=torch.long)
        logits, _, _ = self.model(tokens, self_elo, oppo_elo)
        logits = logits[0].float().masked_fill(~get_legal_moves_mask(board, self.move_indices), float('-inf'))
        index = int(sample_from_logits(logits, 1.0, 1.0))
        uci = self.moves[index]
        if board.turn == chess.BLACK:
            uci = mirror_move(uci)
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise RuntimeError('Maia returned an illegal move')
        result = {'move': uci, 'elapsed_ms': (time.perf_counter() - start) * 1000,
                  'engine': 'maia3', 'maia_rating': int(self_elo[0]), 'opponent_rating': int(oppo_elo[0])}
        if diagnostics:
            probs = torch.softmax(logits, dim=-1)
            result['policy'] = probs.tolist()
            result['history_length'] = len(history)
            result['fen'] = board.fen()
        return result
