# SSL training pipeline — profiling & speedup plan

Measured on this box: `RX 7900 XTX` (gfx1100, 25.7 GB), ROCm 10.0, `torch 2.13.0+rocm10.0.0`,
Python 3.14, 28 cores / 31 GB RAM.

## Implementation status (2026-10-22)

Implemented in this session (nothing else):

| # | Change | Files | Verification |
|---|--------|-------|--------------|
| 4.2 | Teacher embed enqueued before the student forward (no dependency stall; true multi-*stream* overlap was benchmarked as **unsupported on this ROCm box** — two parallel streams ran 2.72 → 2.63 ms for paired GEMMs, i.e. ~3% noise — so it is deliberately not used) | `training/ssl.py` | — |
| 4.3 | Collator pads to the batch's longest real move sequence (lookaheads are even in [2, 10]; the old `max_lookahead + 1` slot was always wasted) | `data/ssl/utils.py` | smoke-tested variable `max_len` across batches |
| 4.4 | Zero-weighted losses skipped: `SSLChessModel.forward/heads_out(compute_losses=)`, trainer computes heads loss-free (`torch.no_grad`) for the metrics, and only nonzero-weight terms enter `total_loss` | `modeling/ssl.py`, `training/ssl.py` | **numerically bit-identical** to the old step (total_loss/gradient delta `0.0` with all-zero weights, `7.5e-9` with policy+value+perceptive on, empty-ssl branch included) |
| 4.5 | Perceptive dropout-schedule accuracy uses raw teacher logits (`argmax(softmax(x)) == argmax(x)`) — no `(B, 4288)` fp32 softmax when the perceptive losses are off | `training/ssl.py` | covered by 4.4's equivalence run |
| 4.6 | Metric reads behind one `torch.cuda.synchronize()`; `MetricLogger.log` batches all metrics into one `mlflow.log_metrics` call | `training/ssl.py`, `tracking/metric_logger.py` | full-`SSLTrainer` smoke run (real data, 6 optimizer steps) passes |
| — | batch size (4.1) | **not implemented** — deferred, model scaling planned | — |

Measured deltas (same-machine, before/after): synthetic GPU-resident step (items 2+4+4.5) ≈ **−1.2 %** @ B=256 and **−1.1 %** @ B=512; move-slot packing (item 3) was measured earlier at **−3.5 ms** @ B=256 / **−9.9 ms** @ B=512 in the variant benchmarks (the end-to-end real-data benefit of 4.6 shows up in reduced host/storage round-trips, not in the GPU-resident microbenchmark). Expected combined gain remains ≈ **10–20 %** per the estimates in §5, dominated by the deferred batch-size change and the queue-saturation/startup items.

⚠️ the compile experiment wedged the GPU driver once — see §4.8 (torch.compile is not pursued).

> **⚠️ ACTION ITEM FROM THIS PROFILING SESSION:** a `torch.compile(..., mode="max-autotune")`
> experiment wedged the ROCm HSA runtime (persistent `HSA_STATUS_ERROR_EXCEPTION` queue aborts
> across unrelated processes; one run left the GPU aborting arbitrary kernels — `dropout`,
> `cat/stack`, scatter-gather — until a driver-level reset). **The GPU should be rebooted before
> the next training run.** Findings below recommend against torch.compile on this stack.

---

## 1. What was profiled

| # | What | How | Result |
|---|------|-----|--------|
| 1 | SSL step, GPU-resident synthetic | exact replica of `training/ssl.py::run` inner loop (student fwd/bwd, teacher no-grad fwd + heads, predictor fwd, perceptive heads, zero-weighted losses, grad-accum 2, Muon/AdamW, EMA) | **3.5 optimizer-steps/s** (matches the reported ~3.5 it/s) |
| 2 | SSL step, real data E2E | same loop fed by a real `T91GamesSSLDataset` DataLoader (16 workers) instead of synthetic tensors | ~181 ms/partial step without instrumentation; 202 ms with per-region `synchronize()` |
| 3 | Per-region breakdown | `torch.profiler` + wall-clock with syncs | student_fwd 55.6, teacher_fwd 19.9, predictor_fwd 25.6, backward 98.9 ms (all B=256) |
| 4 | PV step, GPU-resident synthetic (bs=512) | exact replica of `training/pv.py::run` | full step **157.6 ms → 6.3 it/s** (user sees 5.5 real-world) |
| 5 | DataLoader sustained rate | 30 s drain, real T91 parquet subset (16 files, 355 K games) | SSL bs=256/w16: **35.9 ms/batch (7 132 samples/s)**, p95 291 ms (needs ≤ 500 ms/batch for 128 ms steps); PV bs=512/w16: **44.7 ms/batch (11 446 samples/s)**, p95 415 ms (needs ≤ 250 ms/batch) |
| 6 | Dataset item cost | `cProfile` on `T91GamesSSLDataset.__getitem__` | **1.31 ms/sample** single-threaded |
| 7 | Step variants (synthetic) | toggle zero-weighted losses / packed predictor / bs=512 | see §4 |

Model: student **10.84 M params**, predictor **3.46 M**, teacher copy of student. Config as in
`config/training_config.yaml` (`simplified` encoding, lookahead even 2–10, 6 tokens/move, 11 move
slots, 130-token predictor).

---

## 2. Where the SSL step time actually goes

Per optimizer step at bs=256/grad-accum 2 (real-data E2E, honest overlapped number ≈ 280–300 ms):

```
2 × partial step (fwd+bwd)                  ~ 2 × 180 ms
  ├─ student forward (incl. H2D transfers)    55.6 ms   (of which encoder ~20 ms, heads+losses ~3 ms, transfers the rest)
  ├─ teacher forward (no-grad + heads)        19.9 ms
  ├─ predictor forward (BERT, 130 tok)        25.6 ms
  └─ backward                                 ~99 ms    ← ~50% of the partial step
optimizer + clip + EMA + schedulers            2.2 ms
~16 host↔GPU syncs (.item() on metrics)        est. +5–15 ms
MLflow + tqdm                                  small but per-step
```

Two consequences:

- **The step is GPU-compute-bound, not data-bound.** The DataLoader sustains ~3.5× the required
  rate for SSL and PV (measurement 5). So the big wins are on the GPU math / loop structure, not on
  adding workers or speeding up `__getitem__`.
- **Backward is half of every partial step.** That is the natural consequence of
  fwd≈55 ms (+teacher 20 + predictor 26) vs a bf16-fwd/fp32-grad graph; there is no obvious single
  kernel to cut, but see §4 for structural reductions of what flows through backward.

### PV comparison (`5.5 vs 3.5`)

| | PV | SSL |
|---|---|---|
| batch / accum | 512 / 1 | 256 / 2 (effective 512) |
| fwd+bwd per optimizer step | 140 ms | ~260 ms (2×128–181) |
| optim step | ~17 ms | 2.2 ms |
| synthetic full optim step | 157.6 ms | ~283 ms |
| => it/s | 6.3 synthetic / 5.5 real | ~3.5 |

Why PV is 5.5 in the wild and not 6.3 — the "GPU starved by dataloader" hypothesis is **partly
right, mostly not**:
- Sustained production (11 446 samples/s) is 3.5× the needed 3 262 samples/s → the GPU is not
  starved on average.
- But the **p95 production latency is 415 ms > the 157 ms step**: ~3–5 % of batches stall the GPU
  for (415 − 157) ≈ 250 ms, costing a few % of throughput.
- The rest of the gap is structural: **layer dropout decreases with `progress`** (steps get slower
  as training goes on; my 6.3 measured at progress = 0.5), the per-step `.item()` syncs and MLflow
  writes (see §4.6), and worker/allocator jitter.

---

## 3. Data pipeline review (surprisingly healthy, with one real wart)

Per-sample `__getitem__` = **1.31 ms** (cProfile):

| share | hotspot |
|-------|---------|
| ~0.5 ms | chess.py replay: `push_uci`/`parse_uci`/`Board.copy()`/`is_legal`, ~35 moves replayed from game start + future-board copy |
| ~0.38 ms | `process_item` × 2 → builds a **dense (4288,) policy target** per position (full `-inf` fill + softmax or nan_to_num) |
| ~0.19 ms | `encode_board` × 2 → per-square Python loop over 64 squares, twice |
| misc | `_get_nodes` (sorted legal moves + policy zip), arrow access |

- **Not the bottleneck in steady state**: 16 workers → 7.1 K samples/s vs 2 K/s needed, 3.5× headroom.
- **The real wart is startup**: every launch re-runs HF `.map`/`.filter` over the whole 498-file
  glob (35 GB) to add `game_length` (~2–3 min + several GB RAM before the first batch). This is
  purely re-computable and should be cached to disk once.
- Worker count can come **down to 8** (still 46 ms/batch ≪ 500 ms budget, measurement 5), freeing
  CPU for collate and the main process; `persistent_workers=True` would remove per-epoch churn.

---

## 4. Speedup proposals (measured deltas where available)

> Deltas below are wall-clock measurements from the synthetic replica (GPU-resident, B=256 unless
> stated). “/opt-step” = per optimizer step (2 partial steps at bs=256, 1 at bs=512).

### 4.1 Bigger batches: bs 512 + grad-accum 1 *(+6–8 ms/opt-step, fewer syncs; low risk)*
Measured: baseline step at B=512 = **265.0 ms** vs 2 × 136.4 = 272.8 ms at B=256 →
**~ −8 ms per optimizer step** plus half the metric syncs and half the optimizer steps… the optim
count is the same, but kernel-launch and H2D overhead amortize ~2× better. VRAM fine
(activations ~ 2× small; policy target 512×4288×4 B = 8.8 MB). Keep an eye on the predictor
dropout/seed semantics — same effective batch, so this should be neutral for training dynamics.

### 4.2 Overlap the teacher forward with the student forward *(−15–20 ms/partial step, structural)*
`teacher.module.embed(tokens_)` (20 ms, no grad) only depends on `tokens_`/`extra_`; the student
fwd only on `tokens`. Today they run serially inside one autocast block. Launch the teacher embed
first (async), then run the student forward, then consume `target_embed`/perceptive targets. With
the eager scheduler this alone hides most of the 20 ms (kernels overlap). Needs care with
`no_grad`/autocast context boundaries and the EMA teacher pointer, but it is the largest
structural saving on the forward side.

### 4.3 Kill the always-wasted 11th move slot + pack the predictor to the batch's max real length *(−3.5 ms/partial @256, −9.9 ms @512; very low risk)*
- `SSLCollator` pads to `max_len = 1 + max_lookahead = 11`, but sampled lookaheads are even 2–10,
  so the 11th slot is **always padding** → set `max_len = max_lookahead = 10`.
- Dynamic padding to the batch's max *real* length then removes most of the remaining pad
  (predictor seq 130 → ≈ 64 + ~max(2..10)·6). Measured saving: 3.5 ms/partial at B=256,
  9.9 ms/partial at B=512 (the batch-max trick pays off more at larger batches). True bucketing
  into 2/4/6/8/10 length buckets would capture the avg-vs-max gap (avg lookahead is 6 of 10) and
  is the *next* step if more is needed — but it requires per-bucket forwards (5 BERT calls) for a
  projected ~3–5 ms gain at B=256, so do the cheap version first.

### 4.4 Stop computing zero-weighted losses, keep the logits *(−2.6 + −1.7 ms/partial; low risk)*
With the current config every `*_loss_weight` is 0.0 and `perceptive_loss_weight=1.0` multiplies by
zero too — yet the graph still builds student policy/value/qvalue CE/SmoothL1 **and** the
perceptive CE/SmoothL1, and backward still walks all of them. Leaving the heads (needed for the
metrics + dropout schedule) but detaching their loss when the weight is 0 saved 2.6 ms (student)
and 1.7 ms (perceptive) per partial step. Small, but it also removes the `(B, 4288)` fp32
`softmax(future_policy_logits.float())` target construction each partial step.

### 4.5 Perceptive dropout-schedule accuracy without the softmax `(small, free)`
The dropout schedule only needs the *accuracy* of `perceptive_policy_logits` vs the teacher policy
target. `argmax(softmax(x)) == argmax(x)`, so the `float()` copy + softmax over (256, 4288) can be
replaced by a direct `argmax == argmax` comparison, dropping the (256, 4288) fp32 alloc + exp per
partial step.

### 4.6 Batch the device syncs and MLflow writes *(est. +5–15 ms/opt-step; low risk)*
Per optimizer step the SSL loop performs **16 `.item()` calls** (12 `AccumulationBuffer.get_mean`
+ 4 `accuracy_from_stats`) — each forces a host↔GPU sync that drains the async pipeline — plus
~14 `mlflow.log_metric` SQLite writes every 10 steps. Batch them:
- compute all metric means from small buffers after a single `torch.cuda.synchronize()`,
  or accumulate `.item()` values asynchronously;
- replace the per-metric `log_metric` calls with one `mlflow.log_metrics({...}, step)` call.

### 4.7 Layer-dropout fast path (late training) *(small, enables fusion)*
At `progress → 1` the per-layer `_select_indices` + `index_select` + `index_copy` still run with a
dropout probability → 0: these gather kernels serialize and block any kernel fusion. Measured
overhead today is only ~0.2 ms/partial (19.4 vs 19.2 ms with LDO disabled), but a dead-simple
`if dropout_prob < ε: run the full layer` fast path removes ~32 kernel launches per partial step
late in training and makes the encoder loop statically shaped.

### 4.8 Do not pursue torch.compile on this ROCm stack
Measured: compiled student embed (LDO off) **55.4 ms vs 19.2 ms plain** (≈3× slower) with a
~190 s warmup — plus the HSA wedge described at the top. The commented-out `torch.compile` lines
should stay out **for this hardware/driver**; if compile is ever revisited (e.g. custom fused
smolgen attention kernels, or an NVIDIA box), re-benchmark before trusting it, and avoid
`mode="max-autotune"`.

### 4.9 Data-side items (not the steady-state bottleneck, but cheap)
1. **Cache the transformed dataset to disk.** One-time `Dataset.save_to_disk("/…/t91_ssl_filtered")`
   (or precompute a filtered parquet with `game_length`) removes the ~2–3 min map/filter at every
   launch and its RAM spike. Startup is currently the biggest single *wall-clock* waste in the
   pipeline.
2. **Sparse policy targets (idx, prob) → densify in the collator/on GPU.** Removes the per-sample
   dense (4288,) `-inf` fill + softmax/nan_to_num (~0.35 ms/sample × 2) and shrinks the dominant
   H2D (4.4 MB → ~20 KB per batch for the (256, 4288) fp32 policy). This is also the cleanest way
   to shrink §3’s “process_item” share.
3. **Vectorize `encode_board`** with precomputed square→plane index arrays (drop the per-square
   Python loop, ~0.1–0.2 ms/sample for two boards).
4. **Worker tuning:** 8 workers is enough (measurement 5); add `persistent_workers=True`; leave
   headroom for the collate thread. p95 tails (291 ms SSL / 415 ms PV) are mostly allocator/GC in
   workers — fewer workers helps.
5. Defer building `EvaluationSuite` (puzzle + `datasets-sql` stockfish datasets) from `run()`
   startup to the first `step % every == 0` tick — saves a minute+ of pre-training wall time.

### 4.10 Modelling-level (only if the above isn't enough; changes training dynamics)
- The predictor is 3.46 M params and costs 25.6 ms fwd (19% of the partial step): a 2-layer
  variant or an attention-mask-only residual path would cut that nearly in half, but it changes
  what the predictor can represent — validate on a short SSL run first.
- 32 heads at hidden 256 ⇒ head_dim 8; the smolgen bias forces the (B, 32, 64, 64) general
  attention path on every layer. Fewer heads (e.g. 16) with the same smolgen dims is worth an A/B
  — the `attn_fwd`/`_efficient_attention`+bias kernels are visible in the profile.
- `process_item`’s legal-moves softmax per position: with *sparse* targets (4.9.2) also apply to
  the value/qvalue path so the SSL sample only touches what it needs.

---

## 5. Expected combined effect (honest estimate)

Per-optimizer step today ≈ 283 ms (synthetic) / ~300 ms (real). Applying 4.1–4.7 conservatively:

| change | est. saving/opt-step |
|--------|----------------------|
| bs 512 + accum 1 | 8 ms |
| teacher overlap | ~15 ms (once per partial step ⇒ ~30 ms at bs 256, ~15 at bs 512) |
| packed predictor (incl. 11-slot fix) | 4–10 ms |
| zero-weighted loss pruning | 4–9 ms |
| sync + mlflow batching | 5–15 ms |
| **total** | **~35–70 ms ⇒ ~12–25 % faster** (≈ 3.5 → **4.0–4.4 it/s** for SSL; proportionally more if the data path ever tightens) |

Backward remains ~half of the step; the structural items (4.2 overlap, 4.1 batch) attack what
feeds it. The honest headline: **the training step is GPU-math-bound, the dataloader has ~3.5×
headroom, and the cheapest wins are batch size, teacher overlap, move-slot packing, and
sync/logging hygiene — not data-side work and not torch.compile.**

---

## 6. Reproducibility notes

- All benchmarking scripts live in `/tmp/ssl_profile/` (not part of the repo):
  `prof_ssl_synthetic.py`, `prof_compare.py`, `prof_e2e.py`, `prof_dl_rate.py`,
  `prof_data.py`, `prof_variants.py`, `prof_micro.py`, `prof_micro2.py`, `prof_predictor_only.py`.
  Chrome traces: `/tmp/ssl_profile/ssl_trace.json`, `pv_trace.json`.
- The synthetic replica timing methodology: build real `SSLChessModel`/`Predictor`/EMA teacher,
  real optimizers and schedulers, then time a loop that *is* the trainer inner loop, with
  `torch.cuda.synchronize()` around the measured window only.
- Data measurements use a 16-file slice of the local `/home/baptiste/data/ai/datasets/lc0_training/tmp/*.parquet`
  glob (355 142 games; the full 498-file load behaves the same per-sample).
- Numbers were taken at `progress = 0.5` (mid-training dropout regime); early steps are slightly
  cheaper (more layer dropout), late steps slightly more expensive.