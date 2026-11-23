import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
from datasets import load_dataset
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from bumblebot_trainer.data.game_datasets import T91GamesDataset, T91GamesEvalDataset
from bumblebot_trainer.data.iterable_datasets import T91GamesIterableDataset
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

    def test_t91_training_excludes_validation_across_shards_and_workers(self):
        starts = ('e2e4', 'd2d4', 'c2c4', 'b2b4', 'a2a4', 'h2h4')
        games = [f'{start} e7e5 g1f3 b8c6' for start in starts]
        with tempfile.TemporaryDirectory() as directory:
            paths = [str(Path(directory) / f'{index}.parquet') for index in range(2)]
            for path, indices in zip(paths, ((0, 1, 5, 2, 3), (4, 5))):
                pq.write_table(pa.table({
                    'fen': pa.array([None] * len(indices), type=pa.string()),
                    'movelist': [games[index] for index in indices],
                    'policies': [[[100]] * 4 for _ in indices],
                    'qvalues': [[0.0] * 4 for _ in indices],
                    'dvalues': [[0.5] * 4 for _ in indices],
                }), path, row_group_size=1)

            def load_local(_repo, **kwargs):
                return load_dataset('parquet', data_files=paths, cache_dir=directory, **kwargs)

            with patch('bumblebot_trainer.data.t91.HfFileSystem') as filesystem, patch(
                'bumblebot_trainer.data.iterable_datasets.load_dataset', side_effect=load_local,
            ), patch('bumblebot_trainer.data.game_datasets.load_dataset', side_effect=load_local):
                filesystem.return_value.glob.return_value = paths[::-1]
                filesystem.return_value.open.side_effect = lambda path, mode, **_: open(path, mode)
                valid = T91GamesEvalDataset(0, 'lc0', num_games=3)
                mapped = T91GamesDataset(0, 'lc0', num_valid_games=3)
                eval_train = T91GamesEvalDataset(0, 'lc0', mode='train', num_games=3)
                streamed = T91GamesIterableDataset(0, 'lc0', num_workers=4, num_valid_games=3)
                rows = list(DataLoader(streamed.dataset, batch_size=None, num_workers=4, timeout=30))

            self.assertEqual(list(valid.dataset['movelist']), games[3:])
            self.assertEqual(list(mapped.dataset['movelist']), games[:3])
            self.assertEqual(list(eval_train.dataset['movelist']), games[:3])
            self.assertCountEqual([row['movelist'] for row in rows], games[:3])
