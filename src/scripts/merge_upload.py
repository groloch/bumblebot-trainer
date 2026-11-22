#!/usr/bin/env python3
"""Merge per-tar parquet shards into files of at most --max-gb GiB and upload
them to a Hugging Face dataset repo.

Pure pyarrow + huggingface_hub: the `datasets` library is never imported, so
shards are never materialized/converted a second time. At most one input shard
(~150 MB uncompressed) is held in memory at a time; outputs are rolled over
based on the real compressed size already on disk.

Resume behavior:
  - shards already present in the HF repo are not re-uploaded
  - with --skip-existing, if staging/manifest.json matches the current inputs,
    merging is skipped entirely and only missing shards are uploaded
  - with --delete-after-upload, staged shards are deleted once confirmed in
    the repo, keeping disk usage minimal

Usage:
  python3 src/scripts/merge_upload.py ~/Desktop/lc0_training/tmp \
      --repo-id groloch/lc0_selfplay_games \
      --staging ~/Desktop/lc0_training/merged --delete-after-upload
"""
import argparse
import glob
import json
import os
import queue
import shutil
import sys
import threading
import time

import pyarrow as pa
import pyarrow.parquet as pq

GIB = 1024 ** 3

README_TEMPLATE = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: data/shard-*.parquet
---

# lc0 T91 self-play games (parquet shards)

{games:,} games converted from lc0 `training-run2-test91` tars by
`src/scripts/prepare_data.py`.

Columns:
- `fen`: starting position of the game
- `movelist`: UCI moves of the game
- `policies`: per-position policy targets (list of uint8 per position)
- `qvalues`: per-position q values (list of float64)
- `dvalues`: per-position d values (list of float64)
"""

GITATTRIBUTES = "* filter=lfs diff=merge merge=binary -text\n"


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input_dir',
                    help='directory with per-tar parquet shards (e.g. ~/Desktop/lc0_training/tmp)')
    ap.add_argument('--repo-id', default='groloch/lc0_selfplay_games')
    ap.add_argument('--staging', default=None,
                    help='output dir for merged shards (default: <input_dir>/../merged)')
    ap.add_argument('--max-gb', type=float, default=5.0,
                    help='max size per output parquet in GiB (default: 5)')
    ap.add_argument('--string-kind', choices=['keep', 'string', 'large_string'],
                    default='string',
                    help="normalize fen/movelist to this arrow string type "
                         "(older shards are large_string, newer ones string; default: string)")
    ap.add_argument('--no-upload', action='store_true', help='only merge locally')
    ap.add_argument('--delete-after-upload', action='store_true',
                    help='delete a staged shard once it is confirmed in the repo')
    ap.add_argument('--skip-existing', action='store_true',
                    help='if the staging manifest matches the inputs, skip merging and only '
                         'upload shards missing from the repo')
    ap.add_argument('--force-readme', action='store_true',
                    help='overwrite README.md in the repo with a generated dataset card')
    ap.add_argument('--limit', type=int, default=0,
                    help='only process the first N input shards (testing)')
    return ap.parse_args()


def count_games(files):
    from concurrent.futures import ThreadPoolExecutor

    def n(f):
        try:
            return pq.ParquetFile(f).metadata.num_rows
        except Exception as e:
            log(f'WARNING: cannot read metadata of {f}: {e}')
            return 0

    with ThreadPoolExecutor(min(32, len(files))) as ex:
        return sum(ex.map(n, files))


def make_target_schema(sample_file, string_kind):
    schema = pq.ParquetFile(sample_file).schema_arrow
    if string_kind == 'keep':
        return schema
    typ = pa.string() if string_kind == 'string' else pa.large_string()
    fields = []
    for f in schema:
        t = f.type
        if pa.types.is_string(t) or pa.types.is_large_string(t):
            t = typ
        fields.append(pa.field(f.name, t, nullable=f.nullable))
    return pa.schema(fields)  # drop pandas metadata for uniform output


def cast_table(t, schema):
    if t.schema.equals(schema):
        return t
    return pa.Table.from_arrays(
        [c.cast(fld.type) for c, fld in zip(t.columns, schema)], schema=schema)


def main():
    args = parse_args()
    input_dir = os.path.expanduser(args.input_dir)
    staging = os.path.expanduser(
        args.staging or os.path.join(os.path.dirname(os.path.abspath(input_dir)), 'merged'))
    os.makedirs(staging, exist_ok=True)
    max_bytes = int(args.max_gb * GIB)
    slack = min(128 * 1024 ** 2, max_bytes // 8)

    files = sorted(glob.glob(os.path.join(input_dir, '*.parquet')))
    if args.limit:
        files = files[:args.limit]
    if not files:
        sys.exit(f'no parquet files in {input_dir}')
    total_games = count_games(files)
    log(f'{len(files)} input shards, {total_games:,} games, '
        f'{sum(os.path.getsize(f) for f in files) / 1e9:.1f} GB compressed')

    schema = make_target_schema(files[0], args.string_kind)

    api = None
    repo_files = set()
    if not args.no_upload:
        from huggingface_hub import HfApi, whoami
        api = HfApi()
        try:
            api.create_repo(args.repo_id, repo_type='dataset', exist_ok=True)
        except Exception as e:
            code = getattr(getattr(e, 'response', None), 'status_code', None)
            if code in (401, 403):
                sys.exit(f'ERROR: the stored HF token (user {whoami()["name"]}) is read-only. '
                         'Run `huggingface-cli login` with a write token or export HF_TOKEN, '
                         'then rerun. Use --no-upload to only merge locally.')
            raise
        repo_files = set(api.list_repo_files(args.repo_id, repo_type='dataset'))
        log(f'repo {args.repo_id}: {len(repo_files)} files already present')
        if '.gitattributes' not in repo_files:
            ga = os.path.join(staging, '.gitattributes')
            with open(ga, 'w') as fh:
                fh.write(GITATTRIBUTES)
            api.upload_file(path_or_fileobj=ga, path_in_repo='.gitattributes',
                            repo_id=args.repo_id, repo_type='dataset')
            log('uploaded .gitattributes')

    q = queue.Queue()
    uploaded = set()
    failed = []

    def uploader():
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                break
            local, path_in_repo = item
            ok = False
            for attempt in range(1, 6):
                try:
                    api.upload_file(path_or_fileobj=local, path_in_repo=path_in_repo,
                                    repo_id=args.repo_id, repo_type='dataset')
                    ok = True
                    break
                except Exception as e:
                    log(f'upload {path_in_repo} failed (attempt {attempt}/5): '
                        f'{type(e).__name__}: {str(e)[:160]}')
                    time.sleep(min(60, 5 * attempt))
            if ok:
                uploaded.add(path_in_repo)
                log(f'uploaded {path_in_repo} ({os.path.getsize(local) / 1e9:.2f} GB)')
                if args.delete_after_upload:
                    os.remove(local)
                    side = local + '.done'
                    if os.path.exists(side):
                        os.remove(side)
            else:
                failed.append(path_in_repo)
                log(f'GIVING UP on {path_in_repo}')
            q.task_done()

    if api is not None:
        threading.Thread(target=uploader, daemon=True).start()

    manifest_path = os.path.join(staging, 'manifest.json')
    manifest = {'input_dir': input_dir,
                'input_files': [os.path.basename(f) for f in files],
                'games': 0, 'shards': [], 'complete': False}

    def ensure_space(need):
        while api is not None:
            free = shutil.disk_usage(staging).free
            if free > need + 2 * GIB:
                return
            log(f'waiting for disk space (free {free / 1e9:.1f} GB, '
                f'need {need / 1e9:.1f} GB) ...')
            time.sleep(10)

    # ---- resume: reuse staged shards if the manifest matches the inputs ----
    reuse = False
    if args.skip_existing and os.path.exists(manifest_path):
        try:
            with open(manifest_path) as fh:
                prev = json.load(fh)
            if (prev.get('input_files') == manifest['input_files'] and prev.get('complete')
                    and prev['shards']
                    and all(os.path.exists(os.path.join(
                        staging, os.path.basename(s['path']) + '.done'))
                            for s in prev['shards'])):
                reuse = True
                manifest = prev
        except Exception as e:
            log(f'WARNING: cannot reuse manifest ({e}); re-merging')
    if reuse:
        log(f'reusing {len(manifest["shards"])} staged shards from a previous run')
        for s in manifest['shards']:
            local = os.path.join(staging, os.path.basename(s['path']))
            if api is not None and s['path'] not in repo_files:
                q.put((local, s['path']))
            elif api is not None:
                log(f'skip {s["path"]}: already in repo')
    else:
        # ---- merge ----
        pf0 = pq.ParquetFile(files[0])
        md0 = pf0.metadata
        unc0 = sum(md0.row_group(g).column(c).total_uncompressed_size
                   for g in range(md0.num_row_groups) for c in range(md0.num_columns))
        ratio = os.path.getsize(files[0]) / unc0  # compressed bytes per uncompressed byte

        writer = None
        out_f = None
        out_path = None
        cur_entry = None
        shard_idx = 0
        cur_est = 0
        written_uncomp = 0
        cur_rows = 0
        t0 = time.time()

        def close_shard():
            nonlocal writer, out_f, out_path, cur_entry, shard_idx
            nonlocal cur_est, written_uncomp, cur_rows, ratio
            if writer is None:
                return
            writer.close()
            try:
                out_f.close()
            except Exception:
                pass
            size = os.path.getsize(out_path)
            open(out_path + '.done', 'w').close()
            cur_entry['rows'] = cur_rows
            cur_entry['bytes'] = size
            if written_uncomp > 0:
                ratio = size / written_uncomp
            name = cur_entry['path']
            if size > max_bytes:
                log(f'WARNING: {name} is {size / 1e9:.2f} GB > max {args.max_gb} GiB')
            log(f'wrote {name}: {size / 1e9:.2f} GB, {cur_rows:,} games '
                f'({time.time() - t0:.0f}s)')
            if api is not None:
                if name not in repo_files:
                    q.put((out_path, name))
                else:
                    log(f'skip upload {name}: already in repo')
            shard_idx += 1
            writer = None
            out_f = None
            out_path = None
            cur_entry = None
            cur_est = 0
            written_uncomp = 0
            cur_rows = 0

        def ensure_open():
            nonlocal writer, out_f, out_path, cur_entry, cur_est, cur_rows
            if writer is not None:
                return
            name = f'shard-{shard_idx:05d}.parquet'
            out_path = os.path.join(staging, name)
            ensure_space(max_bytes)
            out_f = open(out_path, 'wb')
            writer = pq.ParquetWriter(out_f, schema, compression='snappy')
            cur_entry = {'path': f'data/{name}', 'rows': 0, 'bytes': 0}
            manifest['shards'].append(cur_entry)
            cur_est = 0
            cur_rows = 0

        for i, f in enumerate(files):
            try:
                t = pq.ParquetFile(f).read()
            except Exception as e:
                log(f'WARNING: cannot read {f}: {e} -- skipped')
                continue
            t = cast_table(t, schema)
            est = t.nbytes * ratio
            if writer is not None and cur_est + est > max_bytes - slack:
                close_shard()
            ensure_open()
            writer.write_table(t, row_group_size=min(t.num_rows, 100_000))
            cur_est += est
            written_uncomp += t.nbytes
            cur_rows += t.num_rows
            manifest['games'] += t.num_rows
            if (i + 1) % 100 == 0:
                log(f'{i + 1}/{len(files)} inputs merged, {manifest["games"]:,} games, '
                    f'shard {shard_idx} at ~{cur_est / 1e9:.2f} GB, '
                    f'{len(uploaded)} uploaded ({time.time() - t0:.0f}s)')
        close_shard()
        manifest['complete'] = True
        log(f'merge done: {manifest["games"]:,} games in {len(manifest["shards"])} shards '
            f'({time.time() - t0:.0f}s)')

    # ---- wait for uploads ----
    if api is not None:
        q.put(None)
        q.join()

    with open(manifest_path, 'w') as fh:
        json.dump(manifest, fh, indent=1)

    if api is not None:
        if 'manifest.json' not in repo_files:
            api.upload_file(path_or_fileobj=manifest_path, path_in_repo='manifest.json',
                            repo_id=args.repo_id, repo_type='dataset')
            log('uploaded manifest.json')
        if args.force_readme or 'README.md' not in repo_files:
            rm = os.path.join(staging, 'README.md')
            with open(rm, 'w') as fh:
                fh.write(README_TEMPLATE.format(games=manifest['games']))
            api.upload_file(path_or_fileobj=rm, path_in_repo='README.md',
                            repo_id=args.repo_id, repo_type='dataset')
            log('uploaded README.md')

    log(f'DONE: {manifest["games"]:,} games, {len(manifest["shards"])} shards, '
        f'{len(uploaded)} uploaded this run, {len(failed)} failed')
    if failed:
        log('failed shards: ' + ', '.join(failed))
        sys.exit(1)


if __name__ == '__main__':
    main()
