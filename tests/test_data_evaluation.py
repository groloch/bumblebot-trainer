import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
from datasets import load_dataset
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from bumblebot_trainer.config import EvaluationConfig
from bumblebot_trainer.data.game_datasets import (
    LichessPuzzlesDataset, T91GamesDataset, T91GamesEvalDataset,
)
from bumblebot_trainer.data.iterable_datasets import T91GamesIterableDataset
from bumblebot_trainer.data.utils import VariationNode, encode_board, process_item
from bumblebot_trainer.eval.evaluation import PuzzleEvaluator, T91Evaluator
from bumblebot_trainer.modeling.utils import HeadOutput
from bumblebot_trainer.utils import ChessConstants, get_move_id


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

    def test_puzzles_rank_and_normalize_legal_moves_including_underpromotion(self):
        dataset = object.__new__(LichessPuzzlesDataset)
        dataset.encoding = 'custom_history'
        dataset.split = 'valid'
        dataset.TAGS = ('test',)
        dataset.puzzle_lens = np.ones(2, dtype=np.int64)
        dataset.puzzles_lengths = np.cumsum(dataset.puzzle_lens)
        dataset.num_puzzles = dataset.len = 2
        dataset.dataset = [
            {'fen': chess.STARTING_FEN, 'moves': ['e2e4', 'e7e5'], 'rating': 1000, 'themes': []},
            {'fen': '7K/8/8/8/8/8/p7/7k w - - 0 1', 'moves': ['h8g8', 'a2a1n'],
             'rating': 1000, 'themes': []},
        ]
        logits = torch.zeros(2, ChessConstants.NUM_POLICY_CLASSES)
        logits[:, 0] = 100  # a1a1 is always illegal
        for i, row in enumerate(dataset.dataset):
            target = get_move_id(chess.Move.from_uci(row['moves'][1]), chess.BLACK)
            logits[i, target] = 2

        with patch('bumblebot_trainer.eval.evaluation.LichessPuzzlesDataset', return_value=dataset):
            evaluator = PuzzleEvaluator(
                torch.nn.Identity(), EvaluationConfig(
                    every=1, batch_size=2, num_workers=0, prior_elo_mean=1500,
                    prior_elo_std=1000, elo_min=200, elo_max=3800, elo_step=2,
                ),
                'custom_history', torch.device('cpu'), use_mlflow=False,
            )
        with patch.object(evaluator, '_policy_logits', return_value=logits):
            metrics = evaluator.run(step=0)

        legal_probabilities = []
        for row in dataset.dataset:
            board = chess.Board(row['fen'], chess960=True)
            board.push_uci(row['moves'][0])
            legal_probabilities.append(np.exp(2) / (np.exp(2) + board.legal_moves.count() - 1))
        self.assertEqual(metrics['puzzle/move_accuracy'], 1.0)
        self.assertEqual(metrics['puzzle/solved_rate'], 1.0)
        self.assertAlmostEqual(metrics['puzzle/confidence'], np.mean(legal_probabilities), places=6)

    def test_t91_policy_metrics_use_only_legal_moves_overall_and_by_phase(self):
        boards = [
            chess.Board(),
            chess.Board('7K/8/8/8/8/8/p7/7k b - - 0 1'),
            chess.Board('rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'),
        ]
        nodes = [
            [VariationNode('e2e4', probability=0.75), VariationNode('d2d4', probability=0.25)],
            [VariationNode('a2a1n', probability=1.0)],
            [],
        ]
        logits = torch.zeros(3, ChessConstants.NUM_POLICY_CLASSES)
        logits[:, :3] = 100  # Illegal moves with higher logits than any legal move.
        logits[0, get_move_id(chess.Move.from_uci('e2e4'), chess.WHITE)] = 2
        logits[1, get_move_id(chess.Move.from_uci('a2a1q'), chess.BLACK)] = 2
        logits[1, get_move_id(chess.Move.from_uci('a2a1n'), chess.BLACK)] = 1
        dataset = []
        expected_kl = []
        for row, (board, labels, phase) in enumerate(zip(boards, nodes, (0, 2, 2), strict=True)):
            sample = process_item(
                board, labels, 'simplified', value=torch.tensor([1., 0., 0.]),
                qvalue=1.0, policy_valid=True,
            )
            targets = sample[1]
            targets['game_phase'] = torch.tensor(phase)
            legal_ids = [get_move_id(move, board.turn) for move in board.legal_moves]
            targets['policy'][0] = 4.0  # Exercise masking on the target distribution too.
            if legal_ids:
                expected_kl.append(torch.nn.functional.kl_div(
                    logits[row, legal_ids].log_softmax(-1), targets['policy'][legal_ids], reduction='sum',
                ).item())
            dataset.append(sample)
        self.assertTrue(boards[-1].is_checkmate())

        model = torch.nn.Module()
        model.embed = lambda tokens, **_extra: (tokens, None)
        model.policy_head = lambda *_args: HeadOutput(logits, None)
        model.value_head = lambda *_args: HeadOutput(torch.zeros(3, 3), None)
        with patch('bumblebot_trainer.eval.evaluation.T91GamesEvalDataset', return_value=dataset):
            evaluator = T91Evaluator(
                model, EvaluationConfig(
                    every=1, batch_size=3, num_workers=0, prior_elo_mean=1500,
                    prior_elo_std=1000, elo_min=200, elo_max=3800, elo_step=2,
                ),
                'simplified', torch.device('cpu'), use_mlflow=False,
            )
        metrics = evaluator.run(step=0)

        self.assertEqual(metrics['t91/policy/accuracy'], 0.5)
        self.assertEqual(metrics['t91/policy/top3_accuracy'], 1.0)
        self.assertAlmostEqual(metrics['t91/policy/kl_divergence'], np.mean(expected_kl), places=6)
        for phase, top1, kl in zip(('opening', 'endgame'), (1.0, 0.0), expected_kl, strict=True):
            prefix = f't91/policy/phase/{phase}'
            self.assertEqual(metrics[f'{prefix}/accuracy'], top1)
            self.assertEqual(metrics[f'{prefix}/top3_accuracy'], 1.0)
            self.assertAlmostEqual(metrics[f'{prefix}/kl_divergence'], kl, places=6)
        self.assertAlmostEqual(metrics['t91/value/wdl_loss'], np.log(3), places=6)
