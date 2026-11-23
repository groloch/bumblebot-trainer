"""CPU regressions for SSL batching and empty streaming workers."""
import unittest
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from unittest.mock import patch
from types import SimpleNamespace

import chess
import torch
from torch.utils.data import DataLoader

from bumblebot_trainer.data.ssl.utils import SSLCollator, encode_both_boards
from bumblebot_trainer.data.ssl.datasets import T91GamesIterableSSLDataset
from bumblebot_trainer.data.iterable_datasets import (
    T91GamesIterableDataset, LichessStandardIterableDataset,
)
from bumblebot_trainer.data.utils import get_lichess_files_for_year


class SSLDataLoaderTests(unittest.TestCase):
    def sample(self, ssl_valid=True):
        return encode_both_boards(
            board=chess.Board(), nodes=[], nodes_=[], encoding='lc0',
            min_moves=0, move_idx=0, target_idx=2 if ssl_valid else 0,
            movelist=['e2e4', 'e7e5'], ssl_valid=ssl_valid,
            policy_valid=False, value_valid=False,
        )

    def test_future_metadata_with_eight_workers(self):
        sample = self.sample()
        loader = DataLoader(
            [sample] * 8, batch_size=2, num_workers=8,
            collate_fn=SSLCollator(10), timeout=30,
        )
        batches = list(loader)
        self.assertEqual(len(batches), 4)
        for batch in batches:
            for key, value in sample[-1].items():
                torch.testing.assert_close(batch[-1][key], torch.stack([value, value]))

    def test_empty_future_metadata(self):
        batch = SSLCollator(10)([self.sample(False)])
        self.assertEqual(batch[1].shape[0], 0)
        for value in batch[-1].values():
            self.assertEqual(value.shape[0], 0)

    def test_empty_stream_terminates(self):
        for cls in (T91GamesIterableDataset, T91GamesIterableSSLDataset):
            dataset = object.__new__(cls)
            dataset.dataset = []
            self.assertEqual(list(dataset), [])

    def test_t91_streams_generate_real_targets(self):
        moves = ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6']
        board = chess.Board(chess960=True)
        policies = []
        for move in moves:
            legal_moves = list(board.legal_moves)
            policies.append([100.0 / len(legal_moves)] * len(legal_moves))
            board.push_uci(move)
        item = dict(movelist=' '.join(moves), fen=None, policies=policies,
                    qvalues=[0.2] * len(moves), dvalues=[0.4] * len(moves))
        for cls in (T91GamesIterableDataset, T91GamesIterableSSLDataset):
            dataset = object.__new__(cls)
            dataset.dataset = [item]
            dataset.min_moves = 0
            dataset.max_prediction_depth = 2
            dataset.encoding = 'lc0'
            dataset.temperature = 0.1
            sample = next(iter(dataset))
            targets = sample[4] if cls is T91GamesIterableSSLDataset else sample[1]
            self.assertTrue(torch.isfinite(targets['value']).all())
            self.assertAlmostEqual(targets['value'].sum().item(), 1.0)
            self.assertAlmostEqual(abs(targets['qvalue'].item()), 0.2)

    def test_streaming_releases_arrow_pool_without_losing_rows(self):
        dataset = object.__new__(T91GamesIterableDataset)
        dataset.dataset = list(range(1100))
        with patch('bumblebot_trainer.data.iterable_datasets.pa.default_memory_pool') as pool:
            self.assertEqual(list(dataset._iter_items()), list(range(1100)))
            self.assertEqual(pool.return_value.release_unused.call_count, 5)

    def test_streaming_without_libc_trim_support(self):
        dataset = object.__new__(T91GamesIterableDataset)
        dataset.dataset = [1, 2, 3]
        with patch('bumblebot_trainer.data.iterable_datasets._malloc_trim', None):
            self.assertEqual(list(dataset._iter_items()), [1, 2, 3])

    def test_lichess_file_listing_stops_at_limit(self):
        def files():
            for i in range(100):
                yield SimpleNamespace(path=f'data/{i:04}.parquet')
            raise AssertionError('Listing should stop after 100 files')

        with patch('bumblebot_trainer.data.utils.list_repo_tree', return_value=files()):
            self.assertEqual(len(get_lichess_files_for_year(2025, limit=100)), 100)

    def test_lichess_load_is_capped_across_years(self):
        with patch('bumblebot_trainer.data.iterable_datasets.get_lichess_files_for_year',
                   side_effect=[['a'] * 60, ['b'] * 40]) as files, patch(
                       'bumblebot_trainer.data.iterable_datasets.load_dataset') as load:
            LichessStandardIterableDataset(20, 'lc0', 1600)
            self.assertEqual(len(load.call_args.kwargs['data_files']), 100)
            self.assertFalse(load.call_args.kwargs['fragment_scan_options'].pre_buffer)
            self.assertEqual(load.call_args.kwargs['columns'],
                             ['WhiteElo', 'BlackElo', 'movetext'])
            load.return_value.reshard.assert_not_called()
            self.assertEqual(files.call_count, 2)
            self.assertEqual(files.call_args.kwargs['limit'], 40)

    def test_streaming_does_not_scan_all_parquet_metadata(self):
        with patch('bumblebot_trainer.data.iterable_datasets.load_dataset') as load, patch(
            'bumblebot_trainer.data.iterable_datasets.exclude_t91_validation_games',
            side_effect=lambda dataset, *args, **kwargs: dataset,
        ):
            load.return_value.num_shards = 23
            T91GamesIterableDataset(min_moves=20, encoding='lc0', num_workers=8)
            load.return_value.reshard.assert_not_called()
            load.return_value.shuffle.assert_called_once()

    def test_two_parquet_files_feed_eight_workers_without_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for start in (0, 8):
                path = Path(directory) / f'{start}.parquet'
                pq.write_table(pa.table({'id': list(range(start, start + 8))}),
                               path, row_group_size=1)
                paths.append(str(path))
            stream = load_dataset('parquet', data_files=paths, split='train',
                                  streaming=True, batch_size=32)
            self.assertEqual(stream.num_shards, 2)
            with patch('bumblebot_trainer.data.iterable_datasets.load_dataset',
                       return_value=stream), patch(
                'bumblebot_trainer.data.iterable_datasets.exclude_t91_validation_games',
                side_effect=lambda dataset, *args, **kwargs: dataset,
            ):
                dataset = T91GamesIterableDataset(20, 'lc0', num_workers=8)
            self.assertGreaterEqual(dataset.dataset.num_shards, 8)
            loader = DataLoader(dataset.dataset, batch_size=None, num_workers=8,
                                timeout=30)
            self.assertEqual(sorted(row['id'] for row in loader), list(range(16)))

    def test_small_stream_is_resharded_before_shuffle(self):
        with patch('bumblebot_trainer.data.iterable_datasets.load_dataset') as load, patch(
            'bumblebot_trainer.data.iterable_datasets.exclude_t91_validation_games',
        ) as exclude:
            load.return_value.num_shards = 2
            T91GamesIterableDataset(20, 'lc0', num_workers=8)
            load.return_value.reshard.assert_called_once_with()
            exclude.assert_called_once_with(load.return_value.reshard.return_value, 500, batch_size=32)
            exclude.return_value.shuffle.assert_called_once_with(
                seed=0, buffer_size=128, max_buffer_input_shards=1,
            )
            self.assertEqual(load.call_args.kwargs['batch_size'], 32)
            self.assertFalse(load.call_args.kwargs['fragment_scan_options'].pre_buffer)


if __name__ == '__main__':
    unittest.main()
