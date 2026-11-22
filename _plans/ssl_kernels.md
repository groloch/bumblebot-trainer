# CFC-backed SSL kernel backend

The backend is opt-in. Existing model parameters, checkpoint keys, FP32 residuals,
BF16 projection/activation rounding and the layer-dropout selection algorithm are
preserved. `auto` currently uses the reference implementation: no architecture
has been promoted for automatic acceleration or learning-quality validation yet.

## Configuration

```yaml
training:
  performance:
    kernels:
      backend: triton  # torch (default), triton, auto
      regions: [norm, routing, attention, loss, activation, heads, predictor]
      strict: false
```

`linear` additionally selects experimental GEMM/activation epilogues for unshared
FFN projections. It must be benchmarked separately from the other regions.
Selecting `triton` without a region list enables every experimental region,
including `linear`; use the explicit profile above or `config/training_kernels_config.yaml`.
Unsupported inputs warn once per region and run the Torch reference. `strict`
rejects unsupported inputs for validation. Device/compiler runtime failures are
not caught or silently retried. Acceleration is configured once after checkpoint
loading/device placement; construct a fresh trainer to change backends.

## Implemented regions

| Region | Implementation |
|---|---|
| `norm` | Row LayerNorm forward/backward; full-hidden Q/K positional addition; SiLU/LayerNorm for Smolgen and board input; residual/pre-norm between CFC attention and FFN; board residual/output norm. Strided QKV slices do not need copies. |
| `routing` | Gather + pre-norm for surviving examples and scatter with identity/selected backward paths. Existing CPU layer selections and the zero-survivor bypass are unchanged. |
| `attention` | 64-square noncausal BF16 attention, including differentiable Smolgen bias and dQ/dK/dV/dBias. Internal padding retains the original head-dimension scale. |
| `activation` | Exact GELU and SiLU with rounded input gradients. |
| `linear` | Optional BF16 GEMM/bias/rounded activation forward; activation backward plus vendor gradient GEMMs. Shared projections retain native AMP cast domains. |
| `heads` | Policy promotion ordering and learned-temperature assembly; learned-query value softmax/pooling and backward. Policy backward remains expressed as Torch operations with its separate rounding boundaries. |
| `loss` | Soft-target CE and backward (label smoothing, non-unit target mass, target gradients), FP32 latent L2 normalization, cosine loss and backward including native epsilon behavior. |
| `predictor` | Move embedding gathers/mask replacement/temporal and role additions; repeated-index gradient accumulation; BERT dropout/residual/LayerNorm; packed QKV forward with three separately rounded input-gradient GEMMs; prepared key-padding mask without host scalar reads. |

Custom operators use `torch.library.triton_op`, registered autograd and traceable
Triton launches. Vendor GEMMs implement the packed QKV projection. Kernel launches
handle runtime batch sizes; a cache regression test checks that changing survivor
counts does not create new normalization specializations. Forward-only teacher
calls and frozen teacher-head input gradients use the same dispatch.

The move-embedding kernel preserves existing token masks. Fused BERT residual
dropout uses a new Philox stream, with a saved 64-bit device seed and logical element
counters; backward regenerates masks. Training-state checkpoints include
`kernel_rng.pth` for model-side CPU/GPU RNG restoration. This does not restore
data-loader iterator/worker state. Atomic embedding-gradient reductions fall
back to Torch when deterministic algorithms are requested.

## Validation and benchmarking

The matched real-data run on RX 7900 XTX (batch 512, progress 0.5, standard Muon
and EMA, 500 warmup steps, three 100-step windows) measured:

| Profile | Median optimizer steps/s | Median step latency | Peak allocated memory |
|---|---:|---:|---:|
| Existing configured pipeline | 3.255 | 305.1 ms | 12.32 GB |
| Triton, excluding experimental `linear` | 3.397 | 291.1 ms | 10.32 GB |

This is **4.36% higher median throughput** and **16.23% lower peak allocated
memory**. Window spreads were 0.59% and 0.72%, respectively. Both runs use the
same source hash, dataset fingerprints and non-kernel configuration, and the
candidate reports zero fallbacks. Initialization, warmup, evaluation,
checkpointing and MLflow are excluded. Full measurements and configuration are
saved in [ssl_kernel_results.json](ssl_kernel_results.json).

The custom GEMM lost about 1.2% against the profile without it in the earlier
resident screen, so the example config excludes that region. It remains
available for tuning. These throughput measurements do not establish learning
quality or support on another GPU architecture.

```bash
SSL_TEST_DEVICE=cuda SSL_TEST_COMPILE=1 .venv/bin/python -m unittest discover -s tests -p test_ssl_kernels.py -v
.venv/bin/python -m src.bumblebot_trainer.benchmark_ssl config/training_config.yaml \
  --kernel-backend triton --kernel-regions norm,routing,attention,loss,activation,heads,predictor \
  --mode end-to-end --warmup 500 --steps 100 --repeats 3 --output /tmp/ssl-kernels/validation
PYTHONPATH=src .venv/bin/python -m bumblebot_trainer config/training_kernels_config.yaml
```

All 44 tests pass with GPU and default-mode compile checks enabled. Tests cover
actual ROCm kernels, an FP64 attention VJP oracle, all relevant input/parameter gradients, frozen
teacher heads, checkpoint keys, noncontiguous upstream gradients, missing/empty
objectives through the production step, dynamic AOT registration, conservative
compilation, promotion order, temperature, zero/below-epsilon latents, masking
and repeated embedding indices. A checkpoint test verifies exact model-side RNG
and stochastic loss replay on the same batch. BF16 attention has cancellation residuals in
analytically zero shared-key bias gradients, so those require absolute error
checks rather than a relative error against zero.

Initial short screens are recorded under `/tmp/ssl-kernels/`; they are screening
evidence, not automatic dispatch promotion or learning-quality evidence.
The earlier `pooled` matrix case disables batched layer indices, while kernel
cases retain the training config's setting. Its kernel-versus-baseline numbers
are not matched comparisons. Final comparisons use the `configured` baseline.
Two earlier real-data passes also exposed batch-dependent normalization JIT
keys; they are diagnostic runs, not the final steady-state measurements.

## Boundaries and remaining experiments

Large GEMMs, the shared Smolgen generator, predictor SDPA, optimizer/clipping
reductions, Muon Newton–Schulz GEMMs, AdamW and EMA retain native/grouped/foreach
implementations. These are real dependency/library boundaries, not a claim that
every operation in the training step has become one kernel.

Generating Smolgen bias inside attention, larger GEMM/norm epilogues, fully fused
policy backward and updates remain separate experiments. The dense-bias path is
the correctness/performance reference. NVIDIA execution and the paired-seed
learning-quality campaign have not been validated by the ROCm kernel tests.
