import unittest

import chess
import torch

from bumblebot_trainer.data.utils import encode_board


class DataEvaluationTests(unittest.TestCase):
    def test_both_history_encodings_use_the_root_perspective(self):
        board = chess.Board()
        positions = [board.copy()]
        for move in ('g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3'):
            board.push_uci(move)
            positions.append(board.copy())

        for root in positions[-2:]:
            with self.subTest(turn=root.turn):
                original_stack = list(root.move_stack)
                expected = torch.zeros(64, 104)
                for index, previous in enumerate(reversed(positions[:len(original_stack) + 1])):
                    normalized = previous if root.turn == chess.WHITE else previous.mirror()
                    offset = index * 13
                    for square, piece in normalized.piece_map().items():
                        channel = (0 if piece.color == chess.WHITE else 6) + piece.piece_type - 1
                        expected[square, offset + channel] = 1
                    expected[:, offset + 12] = previous.is_repetition(2)

                lc0, _ = encode_board(root, 'lc0')
                _, extra = encode_board(root, 'custom_history')
                torch.testing.assert_close(lc0[:, :104], expected)
                torch.testing.assert_close(extra['history'], expected[:, 13:])
                self.assertEqual(root.move_stack, original_stack)
