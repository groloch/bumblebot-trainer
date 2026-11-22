# Standalone ONNX checkpoints in Stockfish evaluation

ONNX is an alternative **model source for Stockfish evaluation only**. It does not change training or puzzle evaluation. The CLI requires choosing exactly one source: a training `--logdir`, or a standalone `--onnx` file. They are mutually exclusive; an ONNX checkpoint must not be passed as a checkpoint override to `--logdir` mode.

Install an ONNX Runtime build for your hardware (`onnxruntime`, `onnxruntime-gpu`, or an appropriate `onnxruntime-rocm` build).

## Evaluate a model from a run directory

This mode reads the model config and PyTorch checkpoint from the run directory:

```bash
PYTHONPATH=src python3 -m bumblebot_trainer stockfish-eval \
  --logdir logs/run_0 config/stockfish_evaluation.yaml
```

An optional final argument may select a PyTorch `.pth` checkpoint. ONNX files are rejected in this mode. Use `--book <path>` to override the opening book (the path is relative to the current working directory unless absolute). CSV books use the FEN in the first semicolon-delimited column; PGN books use each game's final recorded position and ignore its Result header. Positions with no legal moves are skipped:

```bash
PYTHONPATH=src python3 -m bumblebot_trainer stockfish-eval \
  --logdir logs/run_0 config/stockfish_evaluation.yaml --book openings/tournament.csv
```

If `--book` is omitted, the evaluator uses `book_path` from the YAML, or `book.csv` if that setting is absent.

## Evaluate a standalone ONNX checkpoint

This mode does not take or read a model logdir. Set `encoding` in the Stockfish evaluation YAML because there is no model-run config to provide it:

```yaml
encoding: legal  # simplified, legal, or lc0
```

Then pass the ONNX file and the evaluation YAML:

```bash
PYTHONPATH=src python3 -m bumblebot_trainer stockfish-eval \
  --onnx /path/to/policy.onnx config/stockfish_evaluation.yaml
```

The standalone ONNX file is the policy checkpoint; the evaluation YAML still supplies Stockfish, opening-book, batching, and Elo settings. You can override the YAML opening book with `--book <path>`; if neither `--book` nor `book_path` is provided, `book.csv` is used. Results default beside the ONNX file unless `results_path` is set.

## ONNX graph interface

The graph must accept board tokens shaped `[batch, 64, input_size]` and return raw policy logits shaped `[batch, 4288]`. The evaluator masks those logits to legal moves before choosing a move. The `legal` board encoding also supplies a legal-move plane shaped `[batch, 64, 64]`; include that input if the graph requires it. Dynamic batch dimensions are recommended; fixed batch sizes are supported by padding the final inference chunk.

Input and output names are detected from common names and tensor shapes. For non-standard names, set these optional values in the Stockfish evaluation YAML:

```yaml
onnx_tokens_input: board_input
onnx_legal_input: legal_input       # omit if the graph has no legal input
onnx_policy_output: policy_logits
```

ONNX Runtime selects CUDA or ROCm execution when the matching provider is available, otherwise CPU. The evaluator does not convert a PyTorch checkpoint to ONNX; provide an already-exported policy graph.
