from huggingface_hub import HfFileSystem
import pyarrow as pa
import pyarrow.parquet as pq


T91_REPO_ID = 'groloch/lc0_selfplay_games'
T91_GAME_COLUMNS = ['fen', 'movelist']
T91_COLUMNS = [*T91_GAME_COLUMNS, 'policies', 'qvalues', 'dvalues']


def load_t91_tail(num_games, columns=T91_COLUMNS):
    """Read the validation tail in shard order, fetching only the requested columns."""
    if num_games <= 0:
        raise ValueError('num_games must be positive')

    filesystem = HfFileSystem()
    shards = sorted(filesystem.glob(f'datasets/{T91_REPO_ID}/data/*.parquet'))
    if not shards:
        raise ValueError(f'No T91 parquet shards found in {T91_REPO_ID}/data')

    tables = []
    remaining = num_games
    for shard in reversed(shards):
        # Disable read-ahead so the validation split only fetches tail row groups.
        with filesystem.open(shard, 'rb', cache_type='none') as source:
            parquet = pq.ParquetFile(source, pre_buffer=False)
            for group_idx in reversed(range(parquet.num_row_groups)):
                row_count = parquet.metadata.row_group(group_idx).num_rows
                take = min(remaining, row_count)
                if take:
                    table = parquet.read_row_group(group_idx, columns=columns)
                    tables.append(table.slice(row_count - take, take))
                    remaining -= take
                if remaining == 0:
                    return pa.concat_tables(tables[::-1])

    if not tables:
        raise ValueError('T91 parquet shards contain no games')
    return pa.concat_tables(tables[::-1])


def _is_training_game(fens, movelists, validation_games):
    return [game not in validation_games for game in zip(fens, movelists)]


def exclude_t91_validation_games(dataset, num_games, **filter_kwargs):
    tail = load_t91_tail(num_games, columns=T91_GAME_COLUMNS)
    # Game identity survives shard shuffling and worker assignment, and excludes
    # duplicate copies of the held-out games elsewhere in the split.
    validation_games = frozenset(zip(tail['fen'].to_pylist(), tail['movelist'].to_pylist()))
    return dataset.filter(
        _is_training_game,
        input_columns=T91_GAME_COLUMNS,
        batched=True,
        fn_kwargs={'validation_games': validation_games},
        **filter_kwargs,
    )
