"""LC0 encoding must work in fresh spawned workers without extra PYTHONPATH."""
import multiprocessing as mp
import unittest
from unittest.mock import patch

import chess

from bumblebot_trainer.eval.onnx_policy import Lc0OnnxPolicyModel
from bumblebot_trainer.eval.tournament_game_worker import _encode_position
from bumblebot_trainer.utils import get_move_id


def encode_in_worker(fen):
    return _encode_position(chess.Board(fen, chess960=True), 'lc0_native:1')


class Lc0BindingsTests(unittest.TestCase):
    def test_fresh_worker_encodes_both_promotion_colors(self):
        fens = [chess.STARTING_FEN,
                '7k/P7/8/8/8/8/8/7K w - - 0 1',
                '7k/8/8/8/8/8/p7/7K b - - 0 1']
        with mp.get_context('spawn').Pool(1) as pool:
            positions = pool.map_async(encode_in_worker, fens).get(timeout=60)
        for fen, position in zip(fens, positions):
            board = chess.Board(fen, chess960=True)
            self.assertEqual(position['tokens'].shape, (112, 8, 8))
            ids = position['extra']['lc0_move_ids']
            self.assertEqual(set(ids), {get_move_id(move, board.turn) for move in board.legal_moves})
            self.assertEqual(len(ids), len(set(position['extra']['lc0_policy_indices'])))

    def test_missing_encoder_fails_before_loading_graph(self):
        with patch('bumblebot_trainer.eval.onnx_policy._lc0_encoder',
                   side_effect=ImportError('LC0 bindings unavailable')):
            with self.assertRaisesRegex(ImportError, 'LC0 bindings unavailable'):
                Lc0OnnxPolicyModel('unused.onnx', input_format=1)


if __name__ == '__main__':
    unittest.main()
