# SSL performance review and implementation

## Status and scope

Reviewed and implemented against the current working tree on 2026-10-25. Existing
model, head, evaluation and trainer edits were retained. No production runs,
MLflow stores, opening books or existing checkpoints were modified.

The objective is quality per GPU-hour with unchanged student/predictor capacity.
The current LC0-input config has a 17,090,440-parameter student, an EMA copy and a
5,284,992-parameter predictor. Its baseline is approximately **3.23 optimizer
steps/second**, not 3 seconds/step. These are distinct from the smaller-model
historical measurements in `speedups.md`.

**Implemented and validated:** shared production/benchmark step, packed FP32
metrics, independent loss gating, two equivalent pooling rewrites, batched
pinned layer-index transfers, optional cached-counter EMA and grouped Muon, default-mode compiled CE, regional compile controls, head-dimension
padding experiment, loader controls, portable T91 paths, data preparation cleanup,
and bounded quality-experiment tooling.

**Not established:** longer-run learning quality, CUDA/datacenter performance, or
speedups from compiling the encoder/predictor. The 12-hour quality campaign is
provided as an explicit command, not reported as completed. No experimental
dropout schedule or grouped optimizer is silently enabled in normal training.

## Current measurements

RX 7900 XTX, gfx1100, 25,753,026,560 bytes device memory; `.venv`, PyTorch
`2.13.0+rocm10.0.0`, HIP `7.15.26333`, Transformers `5.18.0`. Config: batch 512,
accumulation 1, BF16, 12 x 384 student, 4 x 384 predictor, max lookahead 10,
90% T91 / 5% Lichess / 5% puzzles. Progress held at 0.5 for the first comparisons.

Each resident comparison uses 30 warmup steps and three 100-step windows. Values
below are the median of the three window throughputs, not profiler timings.

| Variant | Steps/s | Relative to reference | Peak allocated memory |
|---|---:|---:|---:|
| Reference algebra, standard Muon, per-step packed metric reads | 3.231 | — | 12.61 GB |
| Pooled value + pooled Smolgen, metric reads every 10 steps | 3.283 | +1.6% | 12.27 GB |
| Above + independent same-shape grouped Muon | 3.423 | +5.9% | 12.28 GB |
| Above + default-mode compiled CE | 3.442 | +6.5% | See machine-readable results |
| Pooled + metric batching + batched layer-index transfer, standard Muon | 3.309 | +2.4% | 12.27 GB |
| Above + grouped Muon | 3.454 | +6.9% | 12.28 GB |
| Above + cached EMA | 3.497 | +8.3% | 12.28 GB |

The reference already shares the new production step and packed metric code. It
is not an untouched historical trainer benchmark; the loss and gradient path is
independently tested against the original loop. Grouped Muon's incremental gain
over pooled/metrics is approximately 4.3%; compiled CE adds approximately 0.6%.

The grouped + pooled real-data run produced **3.098, 3.411, 3.413 steps/s**;
startup was 58.4 seconds and warmup 15.8 seconds. Loader wait across each 100-step
window was 6.5–8.9 milliseconds total. The first window had additional latency
tails; do not substitute its GPU-event p50 for wall-clock throughput. A matching
real-data reference and progress sweep are recorded separately when available.

The progress sweep of reference vs pooled/grouped also measured **3.387 vs 3.611**
steps/s initially (+6.6%) and **3.164 vs 3.370** at completion (+6.5%). Those cases
precede the batched-index change. The final matched real-data reference/grouped
medians were **3.161 vs 3.297 steps/s** (+4.3%), with noticeable window variability.
No universal 6–7% end-to-end claim is made from the resident measurements.

The **final frozen-source, identical-dataset** comparison is the strongest
end-to-end evidence from this session:

| Real-data variant | Three window rates (steps/s) | Median | Change |
|---|---|---:|---:|
| Reference | 3.138, 3.096, 3.181 | 3.138 | — |
| Safe defaults: pooling + index transfer + metric batching | 3.060, 3.151, 3.244 | 3.151 | +0.4% |
| Above + grouped Muon + cached EMA | 3.144, 3.276, 3.412 | 3.276 | +4.4% |

The safe-default end-to-end difference is within window variability; its clearer
benefits are the repeatable resident-batch gain and roughly 3% lower peak memory.
There is warm-up/tail drift in the real-data windows, including a 1.99-second
loader stall total in the first full-opt-in window. Report all windows rather
than presenting the last 3.412 steps/s as the job's average. For a final steady
state acceptance run, increase real-data warmup beyond 30 steps until successive
windows stabilize, and include evaluation/checkpoint/MLflow overhead separately.
All three final cases have the same Python source hash and dataset metadata;
this is checked in `ssl_performance_results.json`.

Individual pooling screens against ten-step metric batching were 3.248 steps/s
for metrics alone, 3.278 for value pooling (+0.9%), and 3.263 for Smolgen pooling
(+0.5%). Both rewrites helped in the isolated tests. These are short measurements,
not learning-quality results.

Cached EMA alone added approximately 0.4% over the pooled/metrics baseline, or
0.9% when combined with grouped Muon. Its state is bitwise equivalent in focused
CPU/GPU checks, but its isolated gain does not justify making it a default.
Measurements were collected as the implementation evolved; each result records
its exact source hash. Later optional paths do not retroactively become part of
older benchmark cases.

Raw results, traces and logs from this session live under `/tmp/ssl-perf/`.
`ssl_performance_results.json` preserves compact measurements and source hashes.
These measurements exclude evaluation, checkpoint I/O, MLflow and progress-bar
formatting; total job throughput must amortize those costs separately.

### Profiling findings

- Encoder and BERT attention dispatch to **efficient fused SDPA** on this stack.
  The original 3D value attention also introduces the math path. Do not assume all
  attention is unfused just because it has a learned bias, or assume that the SDPA
  API guarantees a particular fused backend.
- A full `(512,16,64,64)` BF16 Smolgen bias is 64 MiB per layer. Its generation,
  gradients and attention backward remain substantial capacity-preserving targets.
- Standard Muon accounted for about 10% of traced kernel time; grouping reduced
  that to about 4%. Most remaining cost lies in encoder/predictor matrix math,
  normalization and backward. These instrumented shares are diagnostic, not a
  sum of end-to-end latency estimates.
- Forward CE kernels together accounted for about **0.12%** of traced kernel
  time. A standalone custom policy/value-loss kernel does not clear the planned
  5%-of-step / 3%-end-to-end justification gate. The value loss has only 3 classes.
- ROCm's profiler table included annotation ranges as GPU self time, producing
  misleading percentages above 100%. The benchmark additionally correlates real
  kernel launches with CPU ranges and excludes GPU annotation ranges. Autograd
  worker launches are attributed to the enclosing backward range.
- The real-data queue had enough headroom at 8 workers. Extra worker processes,
  sparse target formats, GPU board encoding and copy-stream prefetching are not
  justified as default changes by this run.
- BF16 autocast does not make every activation BF16. FP32 positional embeddings
  promote the embedding residual to FP32; encoder residuals/QK norms and BERT
  move/position embeddings likewise keep FP32 streams, which linear projections
  repeatedly cast. Reduced-model autocast inspection confirms this promotion.
  Regional compilation/fusion and packing predictor QKV operations while retaining
  separate parameters are better next candidates than blanket bias removal.
- The installed BERT mask builder performs a device scalar read in eager mode
  (observed in the trace). Prebuilt masks or predictor compilation could avoid it,
  but masking, dropout and backward need equivalence tests first. A scalar-read
  CPU duration includes useful GPU work being awaited; it is not all recoverable
  overhead and must not be added to kernel time as another independent cost.

## Changes, invariants and tradeoffs

### Shared step and tracking

`training/ssl_step.py` owns the student/teacher/predictor computation, used by both
`SSLTrainer` and the benchmark. The trainer's `prepare_step()` and `finish_step()`
also share optimizer, clipping and EMA behavior with benchmarks. Dataset/model
construction for benchmarks bypasses run initialization and tracking completely.

Losses are gated independently by their weights and label availability. Frozen
teacher targets use `no_grad`; perceptive decoding remains differentiable into
the predictor. Empty supervision produces no active term; a completely inactive
accumulation window does not update optimizers, schedulers or EMA. Teacher policy
and WDL soft targets, policy smoothing 0.2, reduction semantics, per-microbatch
gradient accumulation and normalization/cosine loss are preserved.

Loss statistics are FP32 and host reads use one packed transfer. Enabled losses
and policy statistics accumulate across the interval; disabled-loss diagnostics
are computed only on reporting steps. Reuse target argmax within the top-1/top-3
calculation. Loss means exclude unsampled diagnostics. Row-count accuracy is
weighted by examples, not averaged per batch. The metric sliding window counts
reporting intervals, so `metric_every: 10` makes its effective horizon longer.

Adaptive predictor dropout retains per-optimizer-step feedback even if reporting
is configured less frequently. The current min=max=0.4 schedule needs no host
feedback. MLflow writes retain their approximately ten-step cadence rather than
becoming per-step writes. Evaluation data is initialized lazily at first use.

### Model rewrites

Both are opt-in runtime implementations, retaining every parameter name, shape,
optimizer grouping and checkpoint key. They are mathematically equivalent, not
bitwise-equivalent in BF16.

1. **Smolgen:** `mean(compress(x)) == compress(mean(x))` for an affine compression.
   Pool before projecting, reducing that projection's work by a factor of 64.
   The nonlinear activation, norm, shared generator and attention bias remain.
2. **Value head:** with the shared query `q`, score using `Wk.T @ q`, pool the
   original squares, then apply `Wv` to the pooled vector. The key bias is constant
   across squares and cancels in softmax. Its parameter is retained with a zero
   gradient so AdamW state/decay behavior remains structurally compatible. Softmax
   accumulates in FP32 for low-precision inputs. CPU FP64 forward/gradient errors
   were around 1e-16; GPU BF16 output/gradient tolerance tests passed.

Head padding is separate: zero-pad q/k/v dimensions to multiples of 32, explicitly
retain the original `head_dim**-0.5` scale, then slice outputs back. This preserves
16 heads and their learned functions but adds arithmetic and memory traffic;
enable only after a backend-specific win. It does not guarantee a faster kernel.

### Optimizers and compilation

`GroupedMuon` groups only independent matrices of the same shape/device/dtype,
with at most 8 per scratch batch. It preserves each matrix's norm, momentum,
Nesterov update, five Newton–Schulz iterations, weight decay and LR adjustment.
It does **not** orthogonalize concatenated parameters. Ordinary Muon checkpoint
state can load into it and vice versa. Batched BF16 GEMM rounding and temporary
storage differ; short-run speed is established, long-run quality remains to test.
Installed standard Muon does not support a foreach flag.

AdamW's `auto`, `foreach` and `fused` settings are explicit experiments. Unsupported
requested implementations fail rather than silently changing the requested case.
EMA already uses the multi-tensor update; its first-update copy, buffers, update
cadence and saved `n_averaged` are retained. `ema_backend: cached` caches parameter
layout and a host update count after device placement/loading, calls the same EMA
function, and increments the saved device counter without reading it each step.
Its first copy, mixed-type buffer copies and reconstruction after resume are
bitwise checked. It must own every teacher update until the next preparation.
No stale teacher/EMA schedule is used.

Compilation is **opt-in, default mode only**, targeting actual callables:
heads, predictor forward, teacher `embed`, or student CFC `compute` regions after
survivor selection. Python progress and selection remain outside compiled CFC
regions; selected batch dimensions are marked dynamic. Fixed move padding is
available for graph reuse. Parameter tensors are not marked as dynamic batches.
Methods are wrapped without replacing modules or changing checkpoint keys.

Ordinary Dynamo unsupported/backend compilation errors warn and fall back to
eager. Device/runtime failures are not swallowed. No max-autotune, explicit CUDA
graphs, backend-forcing environment variables, driver resets, global compiler
suppression or hardware-specific mandatory dependencies are introduced. The old
max-autotune driver failure remains a reason to isolate larger compiler trials.
The CE experiment captured two graphs without reported graph breaks and passed
non-unit soft-target, smoothing and extreme-logit gradient checks.

### Data pipeline

SSL datasets no longer build future policy/value/qvalue labels discarded by the
collator. T91 also stops reconstructing a future board for those unused labels;
the move encoder's future board supplies input encoding, preserving full history.
The general pair helper retains future targets by default for external callers;
SSL dataset implementations explicitly opt out.

With `batched_layer_indices`, CFC draws the same CPU Bernoulli selections in the
same order, concatenates indices and copies them once from pinned memory with
`non_blocking=True`. Per-layer GPU slices preserve the original masks and shape
metadata. The old twelve blocking copies could drain the stream inside the
encoder. This changes neither sampling correlations nor survivor counts, unlike
fixed-cardinality alternatives. CPU/GPU output, gradient and CPU RNG-state tests
pass, including empty selections. Fully disabled/finished dropout bypasses routing.

The collator preserves its source future-extras collection before constructing
the selected dictionary; previously `legal` encoding indexed the overwritten
dictionary. SSL streaming T91 now calls the existing WDL/Q helper rather than
removed helper names. Both fixes have focused regression checks.

Map and streaming T91 accept `data.t91_data_files` (glob or file list), retaining
the historical local glob if absent. This makes measurements portable and allows
explicit dataset subsets without editing library source. Subset measurements
must be labeled as such. Prefetch factor/persistent workers are configurable only
when workers > 0; zero-worker loading remains supported. No persistent dataset
conversion or cache overwrite is performed.

## Configuration and commands

The checked-in training config enables the measured pooling rewrites, batched
layer-index transfer and ten-step metric reads. Older configs retain legacy algebra and per-step packed
reads. All experimental knobs have safe defaults:

```yaml
model:
  encoder:
    layer_dropout_max: 0.4
    layer_dropout_decay: linear  # quadratic means 1 - progress**2
training:
  performance:
    pooled_value: true
    pooled_smolgen: true
    metric_every: 10
    batched_layer_indices: true
    ema_backend: standard        # cached is an opt-in equivalent counter/layout cache
    muon_backend: standard       # or grouped, pending quality validation
    adamw_backend: auto          # or foreach / fused
    loss_backend: eager          # or compiled
    compile_components: []       # heads / predictor / teacher / layers
    pad_attention_heads: false
    fixed_move_padding: false
    prefetch_factor: 2
    persistent_workers: false
data:
  t91_data_files: null            # optional portable glob or explicit list
```

Run from the repo root using `.venv`; module names also work without the `src.`
prefix when `PYTHONPATH=src` is set:

```bash
.venv/bin/python -m src.bumblebot_trainer benchmark-ssl config/training_config.yaml --reference --output /tmp/ssl-reference
.venv/bin/python -m src.bumblebot_trainer benchmark-ssl config/training_config.yaml --pooled --metric-every 10 --muon-backend grouped --output /tmp/ssl-grouped
.venv/bin/python -m src.bumblebot_trainer benchmark-ssl config/training_config.yaml --mode loader --output /tmp/ssl-loader
.venv/bin/python -m src.bumblebot_trainer benchmark-ssl config/training_config.yaml --mode end-to-end --profile 3 --output /tmp/ssl-e2e
.venv/bin/python -m src.bumblebot_trainer.benchmark_ssl_matrix config/training_config.yaml --cases reference pooled grouped --progress 0 0.5 1 --output /tmp/ssl-matrix
```

Benchmarks expose device, progress, warmup/measurement counts, worker/batch size,
loss/optimizer backends and compile controls. Resident inputs model mixed-label
shapes but use random data; they are not a chess-quality experiment. `--reference`
overrides current performance flags. `--pooled`, backend and metric overrides
apply after it. Progress is held fixed; predictor masking uses the configured
minimum probability. Regular training and quality trials retain adaptive logic.

JSON records include exact config, hardware, Python/Torch versions, git revision,
diff hash, all Python source hash (including untracked files), dataset fingerprints
and component weights for real-data runs, memory peaks,
per-window wall rates, GPU event p50/p95, host submission and loader wait, startup,
warmup and compiler counters. `status.json` identifies the current stage. Optional
traces and operator tables are separate from uninstrumented throughput windows.
No per-region synchronizations are inserted into production training.

## Bounded quality campaign and acceptance

```bash
.venv/bin/python -m src.bumblebot_trainer.ssl_experiments campaign config/training_config.yaml --output /tmp/ssl-quality --dry-run
.venv/bin/python -m src.bumblebot_trainer.ssl_experiments campaign config/training_config.yaml --output /tmp/ssl-quality --spent-hours 4
```

The first 12 GPU-hour campaign allocates at most 2 hours profiling, 2 hours
equivalent-change experiments, 2 hours screening and 6 hours paired validation.
The runner handles quality stages only; `--spent-hours` accounts for previous
profiling (default reserves all four hours). It does not consume unused time just
to fill an allocation. It writes all artifacts into the supplied output directory
and launches trials sequentially in isolated process groups with hard deadlines.
Failures stop the campaign; no silent shortened-data/evaluation fallback is used.

Screen baseline 0.4 linear, 0.5 linear, 0.6 linear and 0.4 quadratic for 30 minutes
each at seed 34657. Then compare the best eligible candidate and baseline for one
hour per arm at seeds 34657–34659. Dataset initialization and fixed-suite
evaluations count against trial wall time. Suite construction uses a fixed NumPy
seed 34657 across training seeds and restores the training RNG state. Reserve measured evaluation time before
the final deadline, evaluate at start/intermediate/end, and save the final student.
Every trial uses the same configured architecture, effective batch, losses,
learning-rate schedule, model source and data mix; report steps/examples achieved.

The current student skips approximately 21.7% of layers per sample initially at
max 0.4, 10.8% midway, and zero at completion. The teacher stays full depth. Higher
dropout saves only part of total SSL compute, may reduce learning per example,
changes regularization, and can complicate compilation through survivor counts.
Quadratic decay keeps dropout higher through mid-training; its difference is
necessarily small very early in a short screen. No candidate is a default yet.

Provisional promotion requires better paired-seed mean puzzle Elo, no >0.005
absolute Stockfish policy-accuracy loss and no >0.01 expected-result-MAE increase.
The current Stockfish suite has scalar labels, so its **WDL-derived expected-result
MAE** is the available value guardrail; claiming componentwise WDL ground-truth
MAE would be incorrect. Report all paired deltas and uncertainty. Three short
seeded trials cannot establish 75k-step convergence.

Do not automatically select compiler/optimizer variants from short synthetic
benchmarks for these trials. Set the chosen control in the input config; keep
numerical and dropout comparisons distinguishable. For stronger evidence repeat
the winner and control over full training at equal GPU-hours.

## Deferred work and rejection criteria

| Proposal | Decision / tradeoff |
|---|---|
| Remove all biases | Deferred: student biases are only 0.6% of parameters; most are functional, so removal changes capacity/checkpoints for uncertain speed. Fuse surrounding operations instead. |
| Fewer layers, narrower predictor or fewer attention heads | Excluded from the capacity-preserving track. Would change the learned function class. |
| Teacher/student concurrency | Same-stream reordering provides no overlap. Separate streams need measured headroom and safe EMA dependencies; old hardware observations do not justify a default. |
| Teacherless targets | A detached student future forward still costs a forward, and dropping EMA changes target stability/objective. Separate research, not a free optimization. |
| Less frequent teacher targets / perceptive losses | May save compute but introduces target staleness or changes gradient exposure. Defer until current gains are quality-validated. |
| Fixed-count layer survivors | May improve shape stability but changes Bernoulli sampling correlations and dropout probabilities. Keep existing sampling in the first implementation. |
| GPU Bernoulli + nonzero | Dynamic-cardinality extraction can synchronize. Do not move CPU selection to GPU without measuring the full gather/scatter path. |
| Sparse policy targets | Could reduce CPU allocation/transfers, but the full class denominator and uniform smoothing must remain. Teacher targets are dense; measured loader headroom makes this secondary. |
| Predictor length grouping | Could save padded attention/FFN work, but extra forwards and changing microbatch reductions can offset it. Preserve sampled examples, global reductions and optimizer cadence if tried. |
| Custom fused policy CE | Does not pass measured cost gate. Future implementation must preserve target mass: gradient is `sum(q)*softmax(z)-q`, with `q=(1-epsilon)*target+epsilon/C`. Never replace soft labels by hard indices. |
| Custom attention / fused normalization | More promising than loss-only kernels if remaining profiling supports it. Must preserve differentiable Smolgen bias, original scale and BF16 error tolerances, with portable eager fallback. |
| Activation checkpointing | Trades extra compute for memory. Consider only if memory limits a better effective-batch-preserving microbatch arrangement. |
| Packed predictor QKV | Keep the original Q/K/V parameters and optimizer states separate; pack operations only. Replacing them with one parameter changes Muon's orthogonalization. Compare against compiler fusion before adding a second BERT implementation. |
| Lower residual precision | FP32 residual promotions cause extra casts, but globally casting activations changes numerical behavior. First fuse casts/norms with compilation while retaining precision; lower-precision residuals need separate quality validation. |
| Fewer Muon iterations | Changes optimizer approximation. Grouping already reduces the optimizer share, limiting remaining speed headroom; retain five iterations in the initial campaign. |
| Dataset conversion / extra workers / GPU encoding | No steady-state bottleneck observed. Initialization is measurable but small over full runs; rely on existing HF transform caching before inventing another cache format. |

Retain low-complexity changes only when repeat measurements exceed timing noise.
Complex accelerated paths require at least 3% end-to-end gain; custom kernels
additionally require the target region to exceed 5% of step cost. No NVIDIA
performance claim is made from RX 7900 XTX measurements.

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
SSL_TEST_DEVICE=cuda SSL_TEST_COMPILE=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q src/bumblebot_trainer
git diff --check
```

Coverage includes FP64 value/Smolgen/attention-padding outputs and gradients;
original-loop versus shared-step loss and gradients; frozen perceptive-head input
gradients; independent/empty/inactive objectives; standard-Muon resume and EMA
first-copy/subsequent updates; grouped-Muon state compatibility; LC0 history and
perspectives; legal extras and padding; streaming WDL helper; screening guardrails;
BF16 value gradients; and compiled CE with smoothing, non-unit targets, varying
rows and extreme logits. Larger compiled regions remain opt-in experiments until
their training/evaluation transitions and graph stability are measured. Compiled
heads have additionally passed varying-batch train/eval transitions and checkpoint
key checks; adaptive Python predictor-dropout values may still cause predictor
recompilation and must be inspected in compiler logs. The trial orchestration has
an additional mocked-clock test for evaluation-inclusive budgets and fixed suites;
the full real-data quality campaign remains unexecuted.

Final validation: **26 tests passed with GPU and compiler checks enabled**; package
compilation and whitespace checks passed. Benchmark processes accumulated about
46 minutes of measured process time (including dataset preparation); this is not
the proposed 12-hour quality campaign. Ordinary CPU validation skips six GPU checks.
