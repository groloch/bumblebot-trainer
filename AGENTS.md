# AGENTS.md

## Project overview
- This repo contains the training code for **Bumblebot**, a chess model/training stack.
- The actual Python package lives under `src/bumblebot_trainer/`.
- Four training types are implemented (see `__main__.py` for the `type:` -> trainer mapping):
  - **SSL pretraining** (`type: ssl`), implemented by `SSLTrainer` — JEPA/V-JEPA-2-AC-style self-supervised learning.
  - **PV training / fine-tuning** (`type: pv` / `type: pv_finetune`), implemented by `PVTrainer`. The `pv_finetune` variant loads a pretrained checkpoint via the `pretrained:` config block.
  - **Expert routing heads** (`type: classification`), implemented by `ClassificationTrainer` — small activity/evaluation classifiers on top of a frozen SSL backbone.
- The same package exposes evaluation/tooling entry points: `evaluate` (puzzle + Stockfish-position + held-out T91 suite), `tournament` (model vs model), `stockfish-eval` (games against Stockfish, from a run dir, an ONNX graph, or an expert consortium), and `export` (GGUF).

## Important paths
- Entry point: `src/bumblebot_trainer/__main__.py` (CLI with subcommands; training configs are passed positionally).
- Config examples: `config/*.yaml` (7 files: SSL, PV, PV-finetune, classification, stockfish-eval, tournament, consortium stockfish-eval).
- Core package: `src/bumblebot_trainer/`
- Training logs/checkpoints: `logs/`
- MLflow artifact store: `mlruns/`; SQLite DBs `mlflow.db` (active tracking) and `mlruns.db` live at the repo root.
- Opening book for match evaluations: `book.csv` (repo root; configs under `config/` reference `../book.csv`).
- Non-code but useful context: `docs/` (LaTeX write-up `cwm.pdf`, `10m_opd_experts.md` pipeline description, `stockfish_onnx.md` evaluation notes).
- `src/scripts/prepare_data.py`: standalone lc0/T91 data download + conversion helper.
- `src/jupyter/`: scratch notebooks (non-source).

## How to run
This repo uses a `src/` layout and does **not** include packaging metadata in this directory, so imports work if `src` is on `PYTHONPATH`. `_run.py` at the repo root instead uses `python -m src.bumblebot_trainer ...` (works from the root thanks to namespace packages).

Train a model (any `type` in the config):

```bash
PYTHONPATH=src python3 -m bumblebot_trainer config/training_config.yaml
```

CLI subcommands (all `PYTHONPATH=src python3 -m bumblebot_trainer <command> ...`):

```bash
evaluate --logdir <run_dir> [--checkpoint <path>] [--step N] [--mlflow]
tournament config/tournament_config.yaml [--logdir <run_dir> ...] [--book <path>]
stockfish-eval [--logdir <run_dir> | --onnx <graph.onnx> | --consortium <config>] config/stockfish_evaluation.yaml [checkpoint] [--book <path>]
export <run_dir> [output_path] [checkpoint]
```

See `docs/stockfish_onnx.md` for the `stockfish-eval` modes (logdir / standalone ONNX / consortium are mutually exclusive).

## Runtime assumptions
- `training/utils.py:init_run()` exits if CUDA is unavailable (`sys.exit(1)`).
- Expect a **GPU-only** path for both training and in-process evaluation. This machine runs ROCm builds (see `requirements.txt`; `torch==2.13.0+rocm*`, `amd-torch-device-*`), and training loops use `torch.amp.autocast('cuda', dtype=torch.bfloat16)`.
- Main third-party deps used by the code:
  - `torch`
  - `transformers` (BERT blocks in encoder/predictor/SSL model)
  - `python-chess` (imported as `chess`)
  - `datasets` (HF datasets)
  - `huggingface_hub`
  - `mlflow`
  - `numpy`
  - `regex`
  - `tqdm`
  - `PyYAML`
  - additionally: `gguf` (export), `datasets-sql` (SQL over HF parquet, used by `LichessEvalDataset`), optional `onnxruntime` (only for `--onnx` evaluation), `pandas` (data scripts).

## High-level architecture

### 1. Config layer
Files in `src/bumblebot_trainer/config/` are simple dataclass definitions.
- `training_config.py`: `TrainingConfig`, `DropoutScheduleConfig` (SSL training fields, incl. loss weights)
- `modeling_configs.py`: `ModelConfig`, `EncoderConfig`, `CFEncoderConfig`, `SSLModelConfig`, `PredictorConfig` (plus `EmbeddingCompressorConfig`, `DraftModelConfig`)
- `data_config.py`: `SSLDataConfig` (min moves, prediction depth, encoding, dataset mix, streaming, min elo)
- `tracking_config.py`: `TrackingConfig` (MLflow URI/experiment/enable)
- `evaluation_config.py`: `EvaluationConfig` (puzzle/stockfish-position/T91-valid eval cadence, Elo grid, `t91_valid_games` split size)
- `stockfish_evaluation_config.py`: `StockfishEvaluationConfig` (Stockfish path/elo ranges, game-pair settings, optional ONNX graph names, optional consortium)
- `tournament_config.py`: `TournamentConfig` (rounds, play mode, models, consortium/router, Elo priors)
- Note: `src/bumblebot_trainer/utils.py:normalize_config()` (called by `load_config_file()`) sets `model.input_size` from the board encoding and copies the encoder `intermediate_size` into `model.intermediate_size`; configs on disk must not set `input_size`.

### 2. Data layer
Files in `src/bumblebot_trainer/data/` build chess positions, PV examples and SSL example pairs.

Key files:
- `utils.py`
  - board encoding: `encode_board()` with `simplified` (64x18), `lc0` (64x112) and `legal` (64x82) layouts
  - SAN -> UCI conversion (`san_to_uci`)
  - `VariationNode` + `process_item()`: policy/value/qvalue target construction (policy is a soft distribution over the 4288 move ids; value is WDL; qvalue scalar; `*_mask` validity flags)
  - `WdlDataset` helpers (`_get_nodes`, `_get_wdl_and_q`, `_get_nearest_value` for missing value annotations)
  - game phase heuristics (`get_game_phase`, adapted from Lichess), `parse_result`, `get_lichess_files_for_year`
- `position_datasets.py`
  - `PositionDataset` (abstract base), `LichessEvalDataset` (Stockfish-annotated positions from HF `Lichess/chess-position-evaluations`, filtered/aggregated via `datasets_sql`), `CombinedPositionDataset`, `SinglePositionDataset`
- `game_datasets.py`
  - `GamePositionDataset` (base), `LichessStandardGamesDataset` (HF `Lichess/standard-chess-games`, no value targets), `T91GamesDataset` (lc0 self-play games with dense policy/WDL/qvalue targets; configurable `tag` filter: winning/drawish/losing, opening/middlegame/endgame, tactical/strategical), `T91GamesEvalDataset` (full T91 split with the last N game indices held out as valid; serves every position of them in `eval` mode, samples positions from the rest in `train` mode), `LichessPuzzlesDataset`, `SingleGameDataset`
- `iterable_datasets.py`
  - streaming loaders: `LichessStandardIterableDataset` (min-Elo filter, streams 2023-2025 files), `T91GamesIterableDataset` (streaming T91 with shuffle buffer)
- `data/ssl/utils.py`
  - `encode_both_boards()` builds paired present/future boards
  - predictor move-token encoding: `encode_move_for_predictor()` / `encode_move_sequence()` (6 tokens per move)
  - `SSLCollator` (pads move sequences, indexes valid SSL rows), `PositionCollator` (PV batches), `collate_supervision_targets()` (masks -> per-target indices)
- `data/ssl/datasets.py`
  - `sample_ssl_future_indices()` (even-plies lookahead sampling) and SSL dataset variants:
    `T91GamesSSLDataset` / `T91GamesIterableSSLDataset` (dense targets), `LichessStandardGamesSSLDataset` / `LichessStandardIterableSSLDataset` (no targets), `LichessPuzzlesSSLDataset`, `LichessEvalSSLDataset`
  - `MixedSSLDataset` / `MixedSSLIterableDataset` for weight-based dataset mixing (`dataset_mix` in the SSL config)

### 3. Modeling layer
Files in `src/bumblebot_trainer/modeling/` define the networks.

Core components:
- `embedding.py`: `Embedding` — per-square input projection + learned positional encoding + residual MLP
- `encoders/encoder.py`: `Encoder` (abstract, packs square/CLS outputs), `BertEncoder`, `CNNEncoder` (stub)
- `encoders/cf.py`: `CFEncoder` — Chessformer-style encoder with Smolgen geometric attention bias
- `encoders/cfc.py`: `CFCEncoder` — the current default (`encoder_name: "cfc"`): same as CF plus layer dropout scheduled by training progress; exposes `layer_dropout` (disabled when fine-tuning from a checkpoint)
- `encoders/__init__.py`: `build_encoder()` registry (`bert`, `cnn`, `cf`, `cfc`)
- `heads.py`: `PolicyHead` (attention-style move policy, 4288 logits incl. under-promotions), `ValueHead` (WDL 3-class or scalar qvalue regressor), `SquareHead`
- `model.py`: `ChessModel` — standard PV model (used for `pv`/`pv_finetune` runs and GGUF export)
- `ssl.py`: `SSLChessModel` (embedding + encoder + policy/value/qvalue heads; `embed()` returns square embeddings plus L2-normalized copies; `heads_out()` handles masked-rows indexing), `PredictorEmbedding` (hierarchical move-token embeddings + dropout masking), `Predictor` (BERT model that maps current latent + move sequence -> future latent)
- `classification.py`: `PositionClassificationHeads` — `activity` (strategical/tactical) and `evaluation` (winning/drawing/losing) heads over flattened embeddings
- `utils.py`: `ssl_to_pv_model()` (converts an SSL model into a PV model by copying encoder + embedding + qvalue weights), `load_model_state_dict()` (tolerates legacy checkpoints without the qvalue head), `HeadOutput`

### 4. Training layer
Files in `src/bumblebot_trainer/training/` implement the trainers. All inherit from the `Trainer` base class in `training/utils.py` (declares `run()` / `wrapup()`).
- `ssl.py`: `SSLTrainer` — SSL pretraining (see "Supported training modes")
- `pv.py`: `PVTrainer` — policy/value/qvalue SL used by both `pv` and `pv_finetune`; with a `pretrained:` block it loads `state_dict` from an SSL checkpoint, resets label smoothing to 0 and disables encoder layer dropout
- `classification.py`: `ClassificationTrainer` — freezes a loaded `SSLChessModel` backbone and trains `PositionClassificationHeads` (single AdamW optimizer; activity/evaluation targets derived from the T91 policy/value targets)
- `utils.py`: run init (`init_run` seeds RNGs, starts MLflow run, logs config), `init_logdir` (creates `run_<n>`, copies the source config), `model_parameters`, `wsd_schedule` (warmup-stable-decay), `dropout_schedule` (exponential predictor-dropout ramp), `flatten_config`/`log_config`

### 5. Evaluation / tooling layer
Files in `src/bumblebot_trainer/eval/` implement offline evaluation and match play.
- `evaluation.py`: `PuzzleEvaluator` (lichess puzzle Elo/accuracy/solved-rate/confidence, per-tag and per-elo-bucket), `StockfishEvaluator` (policy accuracy/top-3/KL, WDL & qvalue MAE and centipawn loss, per game phase), `T91Evaluator` (held-out T91 split: policy top-1/top-3/KL, WDL loss, q-value MAE/RMSE/centipawn loss, per game phase), `EvaluationSuite`, `run_evaluation_suite[_from_logdir]`
- `bayes_elo.py`: `bayes_elo` (grid Bayes rating vs fixed opponents), `bayes_elo_ratings` (all-against-all Elo with optional pinned ratings)
- `consortium.py`: `PolicyConsortium` — routes to phase/activity/evaluation experts using the classification router
- `onnx_policy.py`: `OnnxPolicyModel` — runs a standalone policy ONNX graph (input/output name detection; requires `onnxruntime`)
- `stockfish_evaluation.py` + `stockfish_game_worker.py`: paired color-swapped games vs Stockfish (UCI Elo-limited), multiprocess worker pools, sample-based Elo estimate, JSON results
- `tournament_evaluation.py` + `tournament_game_worker.py`: all-against-all model tournaments (policy/sampled/value play modes), Elo via `bayes_elo_ratings`
- `utils.py`: shared bits used by this layer (`load_openings`, `load_run_config`, `resolve_checkpoint`, `resolve_path`, `autocast`, `get_model_embeddings`, `stack_positions`, `padded_legal_logits`, `atomic_write_json`, `encode_position`, `make_dataloader`, `preserve_model_mode`)
- `export.py`: GGUF export of `ChessModel` checkpoints (`type: pv` or legacy `pvtuner` only)

### 6. Tracking layer
Files in `src/bumblebot_trainer/tracking/` provide metrics/logging.
- `metric_logger.py`: `AccumulationBuffer` (device-side accumulation over gradient-accumulation steps), `Meter` (sliding window), `MetricLogger` (avg + MLflow logging)
- `metrics.py`: binary F1, multiclass F1 (via confusion matrix), accuracy, top-k accuracy, MAE — mostly stats-based helpers (`*_stats` accumulators + `*_from_stats` reducers)

## Supported training modes

### `type: ssl`
Implemented by `SSLTrainer` in `training/ssl.py`.
- Trains:
  - student SSL encoder/model
  - EMA teacher (`torch.optim.swa_utils.AveragedModel`, EMA decay) — weights frozen
  - predictor (BERT over masked move-token sequences)
- Losses used:
  - SSL embedding prediction loss (`smooth_l1` vs normalized teacher future latent)
  - policy loss (soft cross-entropy over the move distribution)
  - value loss (smooth L1 on WDL) and qvalue loss (smooth L1, scalar)
  - perceptive future policy/value/qvalue losses through teacher heads (`heads_out` on the predicted latent)
- Uses two optimizers:
  - `Muon` for selected 2D matrix parameters (excl. `*head*`/`*embed*`)
  - `AdamW` for remaining params
  - both under a shared `wsd_schedule` `LambdaLR`
- Predictor masking/dropout is dynamically increased using `dropout_schedule()` based on perceptive policy accuracy (`_update_dropout`).
- SSL dataset mixing is configured through `data.dataset_mix` (t91 / lichess / puzzles / lichess_eval), streaming or map-style.

### `type: pv` / `type: pv_finetune`
Implemented by `PVTrainer` in `training/pv.py` (both types map to the same class).
- Trains `SSLChessModel` with policy/value/qvalue losses (weights from `training.*_loss_weight`), bf16 autocast, gradient accumulation, Muon/AdamW + WSD.
- Data: `T91GamesDataset`, optionally mixed with `LichessPuzzlesDataset` when `data.tag == "tactical"` (tag-filtered PV post-training).
- Runs `PuzzleEvaluator` and `T91Evaluator` (held-out T91 split) every `evaluation.every` steps.
- `pv_finetune` configs add a `pretrained:` block (`logdir`, `checkpoint`) pointing at an SSL run.

### `type: classification`
Implemented by `ClassificationTrainer` in `training/classification.py`.
- Loads a frozen `SSLChessModel` backbone (`pretrained:` is required) and trains `PositionClassificationHeads` with a single AdamW.
- Targets are derived on the fly: activity = tactical when the policy max probability > `data.tactical_threshold` (default 0.6); evaluation = argmax of the T91 value target.
- Checkpoints save the heads only (`training.name`.pth).

## Known gotchas
- `__main__.py` accepts `ssl`, `pv`, `pv_finetune` and `classification` as `type:` (see the `trainers` dict). `config/training_config.yaml` still uses `type: "ssl"`.
- The config-building helpers mutate parts of the raw config dict with `pop(...)` (`_build_configs` pops `dropout_schedule`, `encoder`, `evaluation`; `build_model_config` pops `encoder`). Trainers snapshot `copy.deepcopy(config)` before building, but be careful if you reuse the original config object later in the same flow.
- `T91GamesDataset` / `T91GamesIterableDataset` hardcode a **local, machine-specific parquet glob**: `/home/baptiste/data/ai/datasets/lc0_training/tmp/*.parquet` (previously `Maxlegrec/test91-data` / `groloch/lc0_training_T91_10m` on the Hub — those references are commented out).
- `LichessEvalDataset` depends on the external `datasets-sql` package and only loads a pinned subset of parquet files from `Lichess/chess-position-evaluations`.
- The Stockfish binary path in `config/stockfish_evaluation.yaml` and `config/consortium_stockfish_evaluation.yaml` is machine-specific; `config/` files reference the opening book as `../book.csv` (i.e. the repo root).
- `training/td.py` no longer exists (it was an empty placeholder).
- Large artifact directories (`logs/`, `mlruns/`) and `mlflow.db`/`mlruns.db` are part of the workspace but should generally be treated as outputs, not source.
- `_move_map.py` / `_test.py` do not exist anymore; `_*.py` anywhere is gitignored, with `!__init__.py` / `!__main__.py` exceptions.
- GGUF export (`export`) only supports `ChessModel` checkpoints (`type: pv`, or legacy `pvtuner`); SSL/classification runs are rejected.
- There is no real automated test suite in this directory.

## Data/encoding notes
- Supported board encodings (see `data/utils.py:encode_board` and `utils.py:normalize_config`):
  - `simplified`: 64 x 18 (12 piece planes + 4 castling + halfmove clock + en-passant)
  - `lc0`: 64 x 112 (8-ply history, repetitions, castling, turn, clocks)
  - `legal`: 64 x 82 (simplified + a 64-plane legal-move layer; the legal plane is also exposed as `extra['legal']` for legal-embedding experiments)
- `load_config_file()` (not `__main__.py`) sets model `input_size` from the selected encoding (`{'lc0': 112, 'simplified': 18, 'legal': 82}`) and copies the encoder `intermediate_size` into `model.intermediate_size`.
- Move policy space size is fixed in `ChessConstants.NUM_POLICY_CLASSES = 4288` (64x64 quiet/queen-promotion moves + 8x8x3 under-promotions).
- Move ids are always normalized to the side-to-move perspective using helpers in `src/bumblebot_trainer/utils.py` (`get_move_id` / `get_move_from_id`). Policy targets are soft probability distributions over legal moves (or all-4288 softmaxed variants), value targets are WDL triples, qvalue targets are scalars.

## Checkpointing/logging behavior
- A fresh run directory is created under `training.logdir` as `run_<n>` (`training/utils.py:init_logdir`).
- The source config file is copied into that run directory (used later by every eval/export command to rebuild the model).
- Model checkpoints are saved as `{training.name}.pth` (final) and `{training.name}_step{step}.pth` (periodic, `save_every`).
- `SSLTrainer` additionally saves `muon_optimizer.pth`, `adamw_optimizer.pth`, `muon_scheduler.pth`, `adamw_scheduler.pth`, `predictor.pth` and `teacher.pth` (`AveragedModel`).
- `PVTrainer` saves model weights plus the same Muon/AdamW optimizer and scheduler states.
- `ClassificationTrainer` saves only the classification heads (`{name}.pth`).
- MLflow logging is enabled when `tracking.use_mlflow` is true (`tracking_uri: sqlite:///mlflow.db` by default).

## Recommended agent workflow
1. Read the relevant config in `config/*.yaml` first (there is one per training/eval flow).
2. Check the `type:` field and map it to a trainer inside `src/bumblebot_trainer/__main__.py` (`ssl` -> `SSLTrainer`, `pv`/`pv_finetune` -> `PVTrainer`, `classification` -> `ClassificationTrainer`).
3. Trace data loading from `data/` before changing training code (SQL/parquet paths and streaming readers behave differently; check `data/ssl/` for the SSL pipeline).
4. For evaluation/tournament/export work, read `docs/stockfish_onnx.md` and the `eval/` module before touching match-play code.
5. Treat `logs/`, `mlruns/`, `mlflow.db`, `mlruns.db`, `book.csv`, `src/jupyter/` and `docs/` as non-source artifacts unless the task explicitly targets them.

## Safe areas to change vs avoid
Usually safe to modify:
- `src/bumblebot_trainer/**`
- `config/*.yaml`
- `src/scripts/**`

Avoid touching unless requested:
- `logs/**`
- `mlruns/**`
- `mlflow.db` / `mlruns.db`
- `book.csv`
- `src/jupyter/**`
- `docs/**`
- `_run.py` (scratch driver)

## Minimal validation
There is no dedicated test suite here. A lightweight sanity check is:
```bash
PYTHONPATH=src python3 -m py_compile $(find src/bumblebot_trainer -name '*.py')
```
A slightly deeper check that skips GPU/data loading:
```bash
PYTHONPATH=src python3 -c "import bumblebot_trainer; print('import ok')"
```
Fully training/eval paths require a CUDA/ROCm GPU and the local datasets (`T91GamesDataset` local parquet, HF datasets, `datasets-sql`).