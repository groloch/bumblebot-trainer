# SSL training pipeline — performance review (policy / value)

Scope: full pipeline review (`configs` → data → modeling → training → eval) for the 10 M-param
(`hidden 256`) stack, based on the code as of 2026-10-22 and on observed runs
(`logs/10m_75k_2550` SSL vs `logs/10m_75k_nossl` PV, tournament, MLflow). No code was changed.

The three observed symptoms, and the one-line diagnosis for each:

| # | Symptom | One-line diagnosis |
|---|---------|---------------------|
| 1 | SSL ≈ PV in tournament Elo at equal steps | SSL is measured *by the thing it doesn't optimize for* (single-pass policy argmax), its redundancy is aimed at the predictor, and the predictor is never used at eval time. Per-step, PV spends 100% of gradient budget on the eval metric; SSL spends ~50% on future-latent prediction that only pays off in multi-step settings. |
| 2 | Models threefold-repeat a lot, can't convert winning positions | The model **cannot see history or repetitions** (`simplified` encoding has only a halfmove clock), the policy head output is very flat (fixed `1/√d` scale, 32 heads × dim 8), and label smoothing 0.2 double-softens already-soft T91 targets. Nothing in the model can ever learn "avoid the draw". |
| 3 | Frozen-SSL latent carries more recoverable info (better perceptive top-k) | The latent really did learn to *simulate* (the JEPA machinery works) — but that information only materializes as Elo through **using the predictor at inference**, which the eval pipeline does not do. |

---

## 1. What the pipeline is today (as-run reference)

`config/training_config.yaml` + the copied config in `logs/10m_75k_2550`:
`ssl` 75k steps, batch 512, lr 3e-4 WSD (warmup 1 k), AdamW↔Muon split, EMA 0.999. Losses:
policy 1.0, value 0.3, qvalue 0.0, ssl 0.5, perceptive 1.0. Data: T91 only, `min_moves 30`,
even lookahead 2–10, `simplified` encoding. Model: `cfc` 16 layers, hidden 256, 32 heads
(head_dim 8), smolgen, layer dropout on. Predictor: 4-layer BERT, hidden 256 (~3.5 M params).

The training loop (b32–b40 of the loop, b39 of `heads_out`) computes:
- teacher (EMA, frozen) embed + heads on the future board → `target_embed` (L2-norm. of 64 square
  tokens) and soft `perceptive_target` (policy softmax, value, qvalue logits);
- student embed + student heads (**on the raw, non-normalized embeddings** — see §3.0);
- predictor maps `norm_student_latent + 6-token-per-move sequence (masked at dropout rate)`
  → predicted future latent (raw + normalized);
- `ssl_loss = smooth_l1(pred_norm, target_norm.detach(), beta=0.1)`;
- perceptive losses = **teacher heads applied to the raw predicted latent**, soft-CE on policy,
  SmoothL1 on value/qvalue vs teacher outputs on the true future.

All of it flows through one graph: perceptive + SSL gradients reach the student **only through the
predictor**; only the direct policy/value SL losses reach the encoder directly (`model.forward` →
`heads_out(x)` → losses are added to `total_loss`).

Eval (every 5 k steps and at the end) runs on the **student** (`EvaluationSuite(model=self.model)`),
and the saved checkpoints (`{name}.pth`) are the student. The teacher is saved separately but never
evaluated and never used to produce the final artifact.

---

## 2. Diagnosis of the three observations

### 2.1 Why SSL ≈ PV in tournament Elo (observation 1)

The tournament (40 games, `logs/expert_tournament_results.json`: ssl pinned 2500, nossl 2500 ± 54)
plays **policy argmax** with `claim_draw=True`. In that protocol, Elo is essentially a function of
*top-1 move accuracy on the played positions*. The comparison is per **step**, not per **compute**:

- Per step, PV spends ~157 ms and ~100% of gradient on policy+value (the eval metric). SSL spends
  ~283 ms and a large fraction of a *limited* gradient budget on the future-latent task that does
  not change top-1 accuracy of the current position. The SSL branch computes *57%* of the FLOPs
  used by this codebase per step, yet gives no direct top-1 signal.
- T91 is an **abundant, clean, on-distribution** policy source (lc0 self-play is literally the
  distribution you later evaluate with Stockfish against book positions). Self-supervised
  pretraining has its best ROI when the supervised signal is scarce, noisy or off-distribution —
  none of which is true here.
- The latent quality does improve (user's experiment 3), and that improvement is exactly what a
  **single-token forward pass can't amortize**: a 64-token latent has to be *read out* move-by-move
  or *unrolled* through time to matter, and no production path in this repo does that.

Concrete pipeline consequences to check before blaming the SSL idea itself:

- **Policy is evaluated on the student, not the EMA teacher.** The teacher is usually the better
  policy; SSL gains might be partly hidden in the teacher. (Also the tournament and `export` use
  student checkpoints.)
- **The SSL objective is weak by construction here**: `ssl_loss_unscaled ≈ 0.018–0.022` at
  convergence vs policy CE ≈ 1–4. Smooth-L1 on L2-normalized vectors with `beta=0.1` saturates its
  gradient once the angle is small; the perceptual losses then dominate the gradient budget and
  they are policy/value-shaped — i.e. the "SSL" signal is mostly acting as a weak regularizer of
  the SL heads. That's a *flavor* consistent with "no Elo gain, slightly better latent".

### 2.2 Why threefold repetition and bad winning conversion (observation 2)

Measured in the last tournament file: 23/40 games ended `threefold_repetition`, 26/40 ended drawn,
avg 93 plies — e.g. `... Ra7+ Kf8 Rb8+ Kg7 Rb2 Rh4 Rh2 ...` (king/rook shuffling).

Root causes, in the training stack itself:

1. **The network cannot know a repetition is happening.** `simplified` = 18 planes (pieces,
   castling, halfmove clock, ep). There is no 8-ply history and no repetition flag. The lc0
   encoding (already implemented, `data/utils.py:encode_board`) has both:
   `tokens[:, offset+12] = 1.0` if `b.is_repetition(2)`. Leela solves draw-avoidance because its
   input tells it "this exact position already occurred". This model is blind to it, so no amount
   of training can make it avoid shuffling. **The draw-flood is an input-encoding deficiency more
   than a value deficiency.**
2. **The policy head output is flat.** `attn = q@kᵀ * (256^-0.5) = *0.0625*`; logits over 4 288
   classes end up low-magnitude, so softmax-argmax is indecisive and Top-1 accuracy is
   low-ish (SSL stockfish policy acc ≈ 0.26–0.29, PV at 10 k ≈ 0.25–0.31). A flat distribution
   over quiet shuffles is exactly what produces "king-push loops".
3. **Label smoothing 0.2 is applied on top of already-soft T91 targets.** The T91 policy target is
   a temperature-0.1 softmax: top move ≥ ~0.6–0.9. CE with 0.2 smoothing pulls 20% of the loss
   toward uniform over 4 288 classes, actively flattening the very signal that says "winning move
   exists". For converting winning positions, this is directly counterproductive.
4. **Value supervision is weak** (0.3, WDL regression, and qvalue fully off). A model that only
   vaguely believes it's winning will happily repeat; a model with sharp value (win-prob≈1,
   draw-prob≈0) would prefer almost any forward move. The value head also does **mean-pooling**
   over 64 tokens, which dilutes mate/tactic-related per-square signal.
5. **Loss of opportunity**: invariant positions (drawish, `value≈0.5`) dominate the T91 sample
   (uniform sampling over the game, min_moves=30); winning positions are a tail event. Nothing
   resamples toward sharp positions.

### 2.3 Why the frozen-SSL latent is richer (observation 3, their experiment)

This is the predictable outcome of JEPA-style training and consistent with lab findings
(V-JEPA-2 et al.): the SSL branch trains the encoder so that **a shallow predictor can evolve its
latent through time**, which forces the latent to encode *procedural* information (what moves are
possible, what changes, what the future looks like) rather than only *decision* information
(top-1 move). A fresh predictor on the frozen trunk recovers that information (better perceptive
top-k) while a single policy pass cannot. Key implications:

- The SSL trunk is doing its job; don't "fix" it by adding more direct policy SL on the trunk —
  that just converges the SSL run toward the PV run.
- The missing piece is a **consumer of the latent at inference** (§6). Your experiment is the
  evidence that the payoff exists; the tournament just doesn't measure it.

---

## 3. Weaknesses found in the current implementation (line-level review)

### 3.0 Latent/augment normalization mismatch (small but real)
`SSLChessModel.embed` returns `(sq_emb, x_norm)`; student heads run on **non-normalized** `x`
(`heads_out(x, …)` in `forward`), while the predictor receives `x_norm`. The SSL target is
normalized, the perceptive heads see raw `pred_raw`. Everything is *consistent* within each path
(teacher heads trained on raw embeddings too), but the two paths operate at different scales, and
there is no control keeping student raw embeddings (hence logits) at a sane magnitude. If you add
any head/output scaling (§5.3) this mismatch is where drift will first appear.

### 3.1 Weight initialization — the default stack, and it shows (the user's explicit ask)
Nothing in `modeling/` calls any `init_*`: every `Linear` is PyTorch-default
(U(±1/√fan_in)), every `Embedding` is N(0,1), no residual scaling, no output scaling. At
hidden 256 / head_dim 8 this is measurably suboptimal. Specific problems:

- `PredictorEmbedding.mask_token_embed = nn.Parameter(torch.randn(hidden))` — **std-1** mask
  vector injected into a hidden-256 geometry. This is 8× larger than typical linear scales and
  can dominate the predictor input when token masking turns on (it's currently off, §3.2).
- No **residual-branch scaling** on `MHA.out_proj` / `FFN.linear2` (GPT-2-style 0.1 or
  `1/√(2·n_layers)` scaling, kellerjordan/µ-transfer recipe adapted for Muon).
- Value head final layer default init → the model does **not** start at "≈draw, high entropy",
  which is the standard AlphaZero/TD seed and stabilizes value early (relevant to both symptoms).
- Policy head `p_from/p_to/pk_proj` default init with a fixed 0.0625 scale → early logits are
  noise; equally importantly there is no **learned temperature/scale** on the logits.
- Muon is known to be scale-sensitive; the kellerjordan `Muon` repo deliberately pairs Muon with
  a specific init scheme (small normal + residual scaling). Nothing here does that.

### 3.2 Predictor masking is effectively OFF
`DropoutScheduleConfig(min 0, max 0)` and `policy_accuracy_threshold: 0.8`. Observed perceptive
policy accuracy at 10 k–30 k steps: ≈ 0.2–0.38 — the threshold is never reached, and with
`max_dropout=0` the schedule is a no-op anyway. The predictor thus always sees the **full move
list**, turning the SSL task into "simulate a known move sequence", which the predictor can learn
with almost no information stored in the latent (it can memorize move mechanics). This weakens the
"the latent must compute" property that V-JEPA-style dropout is designed to enforce, and matches
the observation that the latent improvement is real but *soft*.

(Also: masking is **per-token within a 6-token move**; with real dropout, `from_square` is often
visible while `piece_type`/`to_square` is not, so the model can cheat by reconstruction. Whole-move
masking is cleaner.)

### 3.3 Teacher is unused post-training (see §2.1, §6)
- Eval runs on the student; final `bumblebot-ssl.pth` is the student; tournament loads the student.
- `AveragedModel` with `get_ema_multi_avg_fn(0.999)` is correct, but there is no
  teacher-student policy-value gap logged, so the team never sees how much SSL is "ahead" of what
  it reports.

### 3.4 Value/qvalue supervision gap
- In the 75 k run (and repo config): `qvalue_loss_weight: 0.0`; perceptive qvalue is likewise
  gated off (`if qvalue_weight:`). The **scalar value** — the most calibration-friendly signal and
  the one Stockfish eval measures (`qvalue/expected_result_mae`) — is never trained.
- The WDL head is regression over a 3-dim vector; except for the double counting inherent in
  WDL (w+l+d=1), this is fine, but with a **mean-pooled** input it has no global token.
- `LichessEvalDataset` (Stockfish-annotated, high-quality qvalues) exists, is wired into the SSL
  dataset mix (`lichess_eval`), and is **not enabled** anywhere in the configs.

### 3.5 Policy head geometry
- 32 heads ⇒ head_dim 8: attention is spread razor-thin AND the smolgen path still allocates
  `(B, 32, 64, 64)`. The Chessformer paper itself runs with head_dim ≈ d_model/8→/16 (16 heads at
  128–256). This is one of the first A/Bs on the speedups list (§4.10) and it's also a *quality*
  variable, not just a speed one.
- No **QK-norm**: at bf16 with tiny head-dim and fixed 0.0625 scale, logit outliers in the
  attention head are not self-regularized; cheap modern practice is RMSNorm-per-head on q/k.
- No learned logit temperature / scale (see 3.1).

### 3.6 Data-side
- **Only T91, min_moves 30.** No puzzles (tactical sharpness), no lichess_eval (quality qvalue),
  no lichess_std (human futures). For "can't convert winning positions" the tactical endgame
  signal is exactly what's missing.
- Position sampling is **uniform over moves** (and uniform even lookahead 2–10). Value-distribution
  is centered at ≈0.5; sharp endgames are a tail cohort. No |value − 0.5| or phase stratification.
- `min_moves: 30` biases toward middlegame/endgame in *count* of moves, but not toward *decisive*
  positions.
- Repetition/history absent from the input (2.2.1).
- Value labels via `_get_nearest_value` interpolation for sparse games — mild noise, fine, but it
  means ~some value targets are copies from nearby plies.

### 3.7 Optimizer/config hygiene (minor)
- `weight_decay 1e-5` (tiny, fine); grads clipped jointly (fine); WSD floor 0.1× (fine).
- Embeddings + heads are in the **AdamW** group at the same lr as the Muon-scheduled body —
  no separate head lr / embedding-lr knob, no warmup length sweep at this scale. In µ-parlance the
  embedding projection and mask token would get a scale/lr treatment.
- The **prediction target sharpening** is fixed at `temperature=0.1` for all positions
  (`process_item`), including quiet positions where soft targets are arguably better regularizers
  and sharp mates where a temperature of 0.05 would help accuracy.

---

## 4. Re-evaluation of the two planned experiments

### 4.1 "Remove the teacher; keep teacher heads; perceptive losses vs the true future targets"
Mechanics: you can't keep "teacher heads" without the teacher (they're EMA copies of student
heads), so the natural reading is: (a) the **predicted future latent is decoded by the student's
own heads** (probably in `no_grad` on the *target side*), and (b) the perceptive loss compares
those decodings to the **ground-truth T91 targets at the future position**
(`targets['policy_']/['value_']/['qvalue_']` — already computed by the collator and currently
thrown away!). This halves the forward (no teacher embed + no teacher heads), i.e. roughly the
whole 2× student cost, and removes the EMA machinery.

Assessment:
- **Will work on the metric**: direct future-target supervision is a strictly better-posed task
  than matching a moving teacher for *policy/value quality at the future position*.
- **Risks you should price in**:
  1. You lose the *representation-level* target. With only head readouts as the target,
     information that the heads don't need (piece layout, attacks, geometry) is free to vanish
     from the latent — the exact opposite of the "latent is richer" property you measured. This is
     precisely the failure mode V-JEPA/BYOL exist to avoid (target collapse via the decoder
     bottleneck: the student heads are a 2-layer MLP over 256 dims).
  2. Without an EMA reference, nothing stops the student from learning a *degenerate* future
     latent that decodes to a good future policy (since the true future policy is heavily
     determined by the move sequence itself — "eval mode" shortcuts).
  3. You lose the *time-smoothness* of teacher targets (a strength for value).
- **Recommended middle ground** (still fast, keeps the latent property):
  - Keep the EMA teacher but **decouple the EMA from the student heads for the target side** —
    i.e. keep the current architecture; the cost you're trying to cut is the teacher forward.
    Because the teacher is the **EMA of the student**, you can instead compute the target latent on
    the **student, detached, from the previous step's weights** (classic BYOL "stop-gradient"
    trick): run `student(tokens_, no_grad)` and use *that* as the SSL target. The representation
    target task then survives with zero teacher forward, at the price of a less-stable target.
    This is a 1-line-ish change and a clean A/B.
  - Or: keep the teacher but only for the **SSL loss**, and switch perceptive losses to the
    **true future T91 targets** (using the student's own heads on the predicted latent). Best of
    both: latent stays grounded by the teacher task; policy/value readouts become directly
    supervised at the future position.
  - If you do go teacherless: (a) add a variance/collapse guard (§5.2.d), (b) keep the value/qvalue
    readouts on (not policy-only) or the latent degenerates into a policy code,
    (c) architect the decoder as an **MLP on a few CLS/mean tokens** to force compression.

### 4.2 "Legal moves + opponent attacks as perceptive supervision of the predicted latent"
This is the right instinct and is a genuinely different (better) knob than the failed
*input-side* version:

- As **output supervision** it forces the predicted latent to be a real *board model*: it must
  know which moves are legal and which squares are attacked k plies ahead — a much cheaper, more
  information-dense task than 4 288-class policy CE, and it directly prevents the "policy-only
  collapse" failure the teacherless variant above would risk. It's effectively a **grounding
  objective** for the JEPA latent.
- Implementation is cheap because the data layer already computes both for the *future* board:
  - legal moves: `T91GamesDataset._get_nodes` iterates `board.legal_moves`… the *dense policy
    target's support* is exactly the legal-move set (4288-dim binary mask derived from
    `targets['policy_'] > 0`, or `legal[:, ]` reusable). lichess_eval gives legal moves via the PV
    lines; puzzles already push legal moves.
  - attacks: needs a per-position CPU-side computation (`board.attackers(...)`, `chess` is
    fast), ~0.1 ms per position in the workers — negligible.
- Design notes:
  - Use **BCE / focal loss** over the 4288-dim mask (or, cheaper, over the ≤ ~40 *legal* moves
    only, gathered — avoids the 4288-dim dense problem the speedups doc flags for policy).
  - Score it on the **predicted latent** (like the other perceptive heads) and optionally with a
    small weight on the *current* position too (same head, current latent — turns it into a probe
    that also keeps the current latent grounded).
  - Do **not** re-add the legal/attack planes to Q/K input; that variant failed for the reasons in
    §5.4 and this objective makes them redundant again.
- Expected effect: better *future* perceptive heads, safer teacherless variants, and (indirectly)
  better single-step policy because the legal-mask head regularizes the policy-support geometry.

---

## 5. Full improvement catalog

Priorities: P0 = cheap, high-confidence, do first. P1 = moderate effort. P2 = bigger lifts.

### 5.1 Initialization & numerical hygiene (P0) — the explicit ask

Recipe for this codebase (µ-transfer/GPT-2-flavored, Muon-compatible), all in
`modeling/` + a `init_weights()` helper applied in constructors:

| Module | Init | Why |
|---|---|---|
| Embedding proj (`embedding.embedding`), all `Linear` body weights | `normal(0, 0.02)` (or kellerjordan `quantized`) | replaces U(±1/√fan_in); standard small-transformers init |
| `nn.Embedding` tables (move tokens, temporal, role) | `normal(0, 0.02)` | current default N(0,1) is far too big for hidden 256 |
| `mask_token_embed` | `normal(0, 0.02)` (was randn std 1) | stop it dominating masked inputs |
| MHA `out_proj`, FFN `linear2` (residual tails) | ×`0.1` or ×`1/√(2·n_layers)` after above | GPT-2/kellerjordan residual scaling; stabilizes 16-deep stack + bf16 |
| `shared_posembed`, attention bias `shared_gen`, predictor `embed_embed` | keep 0.02-scaled normal; normalize the bias to a smaller side | consistent geometry |
| **Value head final layer** | `normal(0, ~1e-3)` | AlphaZero/TD "start at draw" seed; helps 3-fold behavior and value stability |
| **Policy head** `p_from/p_to/pk_proj` | `normal(0, 0.02)`, biases 0; add a **learned scalar temperature** on the output logits (init ≈ 4–8, i.e. sharper than the current 0.0625 flat scale) | fixes flat-logit indecision (§2.2.2); a single scalar turns into a sharpness knob you can also schedule |
| `LayerNorm` | defaults (weight 1, bias 0) are fine | — |

-> implement the initializations

Additive checks: `PyTorch` default for the encoder's BERT blocks is *already* `0.02`-scale
(transformers library) — the risk is concentrated in **your** modules above, not the BERT bodies.

Also (P0, optimizer hygiene): give the **heads + embeddings a separate (lower) LR or their own LR
decay** — standard for small models — and sweep warmup (1 k/75 k = 1.3% is short; 3–5% is safer
with the new init until you verify loss curves). -> NOT RIGHT NOW

### 5.2 SSL objective & collapse resistance (P0/P1)

a) **Swap `smooth_l1(β=0.1)` on normalized vectors → cosine-similarity loss**
   (`1 − cos(pred_norm, target_norm.detach())`), or MSE on normalized vectors. Cosine gives a
   well-scaled gradient everywhere on the sphere (smooth-L1 saturates near the fixpoint, which is
   *the regime you're in*: 0.018–0.022 ≈ nearly converged angles). V-JEPA-2 and friends use the
   cosine/MSE-on-normalized form for exactly this reason. -> YES

b) **Turn predictor dropout back on, move-level.** Recommend `min 0.05 → max 0.4`, threshold
   `policy_accuracy_threshold ≈ 0.5–0.6` (observed perceptive acc plateaus ~0.3–0.4 at
   10 k–30 k; 0.8 means *never*), and mask **whole moves** (6 tokens together) rather than
   individual tokens. Add the corresponding metric (already logged) to the pbar. -> NO, the predictor needs some information, only having the from-square and not the other information means it needs to infer from what the student encodes in its latent what piece is moving and where: this pushes various information in the encoder latent

c) **Multi-scale lookahead curriculum.** V-JEPA-2-style: start with lookahead ∈ {2,4}, grow to
   {2,…,10} over first ~20% of training. Uniform-2..10 today gives the predictor a target variance
   it can't resolve early, slowing all SSL branches. -> NOT YET

d) **Collapse guard + monitoring (cheap, high value).** Add per-step diagnostics:
   - effective rank of the batch token embeddings (SVD of `(B·64, H)`), mean pairwise token cosine
     similarity, and **grad-norm per module group** (ssl branch vs policy branch vs value branch).
   - a **tiny frozen probe eval** (linear head on the frozen checkpoint, e.g. legal-mask accuracy,
     piece-count regression, value MAE) run at checkpoint time — this is the *right* way to compare
     SSL vs PV latents (your experiment 3 generalized) and the cheapest collapse detector.
   If mean pairwise cosine creeps toward 1.0 / effective rank collapses, add a
   **VICReg-style variance term** or increase ssl weight. -> No collapse is ever observed thanks to perceptive policy. In chess (with lc0 data), the policy is a strong enough signal that has low correlation between one position and the one 2 plies later

e) If you keep smooth-L1: rebalance `ssl_loss_weight` (0.5/1.0) — with cosine loss the natural
   scale is ~O(1e-2) too, so re-tune. -> I dont keep, but i need to monitor other losses to have meaningful loss weights 

### 5.3 Architecture (P0/P1/P2)

| Change | Class | What | Priority |
|---|---|---|---|
| **Head count**: 32 → 8–16 (head_dim 16–32) -> CONFIG change, do not touch it | `encoders/cfc.py` | both quality + speed (`(B,32,64,64)` bias path); A/B 8 vs 16 | P0 |
| **QK-norm** (RMSNorm per head on q and k before `scaled_dot_product_attention`) | `encoders/cfc.py MHA` | bf16 stability at small head dim; standard in modern Chessformer/LLM stacks; watch the "hack" attn_mask path stays flash-friendly | P0/P1 |
| **Learned policy logit scale** (scalar temperature on `PolicyHead` output) -> NOT YET, i will add it right after | `modeling/heads.py` | fixes flat logits, is a sharpness schedule handle | P0 |
| **CLS token** (65th learnable token) for the value/qvalue (and ideally predictor output) instead of mean-pool; keep mean as fallback -> NO because incompatible with smolgen, i could use an attn value head (attn then linear 64h -> 1, or simply linear 64h->1 instead of pool+linear64->1), in any case DO NOT CHANGE IT | `modeling/encoders/encoder.py`, `ssl.py` | value loses per-square dilution; minimal cost (+1 token) | P1 |
| Predictor: **move-level embedding with stop-grad on the current latent** is already fine; consider predicting a pooled/compressed target (e.g. mean of future square tokens) at first to cut predictor cost 4×, revisit V-JEPA-2's design after data/loss fixes land -> NO| `modeling/ssl.py` | 25.6 ms/step is ~18% of the partial step; a 2-layer variant is listed in `_plans/speedups.md` §4.10 | P1/P2 |
| Encoder depth vs width (16×256 → 12×384) -> CONFIG Change | `config/training_config.yaml` | at better init + fewer heads the model is ~30% faster per token; keep param budget | P2 |
| SwiGLU-style FFN -> NOT YET | `encoders/cfc.py FFN` | minor; the paper says it's neutral — skip unless A/B | P2 |
| Hyperconnections -> NO, might work on a bigger model | — | **already tried, don't revisit** (§5.4) | — |

### 5.4 On the two failed experiments (context so you don't re-try blindly)

1. **Legal/attacks to Q/K failed** — expected: (a) it's a *crutch*: exact legal + attack planes are
   almost fully determined by the piece planes, so the layer stack stops learning geometry (zero
   generalization pressure, plus ~10% more params at 10 M scale); (b) making attention "look like
   a legal mask" biases the inductive prior of the wrong component. The smolgen geometric bias
   already carries the spatial prior that this experiment was trying to inject — the right place to
   add legal info is as *supervision* (probe/aux head, §4.2), not as *input features*.
2. **Hyperconnections failed** — typical at this scale: their benefit (long-horizon gradient flow)
   is usually outweighed by increased param count and interaction with the per-block LayerNorms;
   measured neutral in smaller Chessformer-family models. Skip. (If you ever grow to 50 M+ params,
   re-test with a *shared* hyper-connection — but not now.)

### 5.5 Data & sampling (P0/P1)

| Idea | Why | Effort |
|---|---|---|
| **History & repetition input**: switch to `encoding: 'lc0'` (112 planes, 8-ply history, repetition flags) or at minimum add a repetition-count plane to `simplified` -> config | the single most direct lever for the threefold-repeat flood; lc0 itself relies on these planes | P0 (config + data path already exist for lc0) |
| **Enable `lichess_eval` in the mix** (e.g. weight 0.1–0.2): genuine Stockfish qvalues + sharp policy + *scored PV lines* (multi-future SSL pairs already implemented in `LichessEvalSSLDataset`) -> shown to decrese performance | best value/qvalue data available; directly attacks winning-conversion and gives the qvalue/centipawn metrics real supervision | P0 |
| **Enable `puzzles` in the mix** (0.05–0.1) | tactical sharpness; tiny; the "winning conversion" skill is a tactics skill | P1 |
| **Enable `lichess_std` (human futures)** as diversity (esp. in streaming mode with `min_elo` 2000+) | human games differ from lc0's own continuations; cheap diversity for the *future* distribution | P1 |
| **Stratify position sampling by value sharpness**: oversample `|value − 0.5| > 0.35` (and/or endgame tag / few-piece FENs) | winning positions are the tail; today they're sampled ~uniformly | P1 |
| **Sharpening schedule**: policy target temperature 0.1 → 0.05 toward the end of training (or position-dependent: stronger for endgame/tactical) | final sharpness of the decisive move; direct knob for conversion | P1 |
| Label smoothing 0.2 → 0.05–0.1 (see §2.2.3) on the soft T91 targets | un-dilute the policy signal | P0 |
| Cache the filtered T91 parquet + reduce startup (`_plans/speedups.md` §4.9.1) | not quality, but frees iteration budget; every A/B below is 10× cheaper | P0 |

-> all this is config changes, do not modify anything

### 5.6 Value-specific (P0/P1)

- Turn `qvalue_loss_weight` on (0.3) in SSL and PV-FT: scalar expected-result regression is the
  metric the Stockfish/centipawn eval uses, and it's the input to the "draw-repulsive" scoring
  below.
- Perceptive qvalue already implemented in the trainer — it's gated off by `qvalue_weight`;
  enabling it costs nothing extra.
- Consider **draw-augmented value**: with T91's `dvalues` you already have a draw component;
  a loss term `+ λ·max(0, d̂ − 0.1)` for near-terminal endgames pushes the model out of
  "everything is a draw" (helps 3-fold, but keep λ small to avoid value distortion).
- CLS-value pooling (§5.3).

### 5.7 Eval-time / deployment

- **Evaluate and save the EMA teacher.** Log teacher-vs-student puzzle Elo / policy acc at each
  eval tick; ship the teacher checkpoint for tournaments & export when it wins (it usually does for
  SSL). Also disables the "student-only" blind spot in §2.1.
- **Draw-averse play as a stopgap**: the tournament/eval loop can penalize moves that replay a
  position seen in the last 8 plies (the model can't see them; the game loop can). This isn't model
  quality but fixes the 58%-drawn artifact *today* and un-skews Elo measurements.
  With `play_mode: value`, add a small bonus for non-repetitive children.
- **Use the predictor at inference — the actual payoff.** For a position, take the top-k moves
  (policy), unroll each for 2–4 plies with the predictor, decode each predicted latent with the
  (teacher) value/policy heads, and pick the move optimizing
  `expected_result − λ·draw_prob + ε·policy` (or a simple "improved policy via future agreement":
  average teacher-policy over predicted futures). This is the *only* mechanism in the current
  design that converts the richer SSL latent into Elo; your §2.3 experiment shows the raw material
  is there. Cost is modest (k predictor forwards ≈ k × 25 ms on GPU, per position, and can be
  batched across candidate moves). Prototype it as the tournament `play_mode: plan` before
  changing training.
- Optional: **tournament flips to `sampled`** temperature play — more elo-informative than argmax
  for close models, and the repetition artifact shows up differently.

### 5.8 Training budget & comparison protocol

- At equal **steps** SSL is at a structural compute disadvantage (teacher+predictor ≈ +40–80%
  fwd). Re-baseline the SSL-vs-PV comparison **per compute** (e.g. SSL 75 k vs PV 130 k) — the
  Elo-per-FLOP story may already be in SSL's favor.
- With checks split by module (§5.2.d), verify the SSL branch isn't silently ~0 (it is currently
  weak: 0.5 weight over an 0.02-magnitude smooth-L1).

---

## 6. Changes for this iteration

Scope as decided by the annotations in §5: **three code changes + config-only knobs**. No
architecture/encoder/value-head/predictor changes.

### 6.1 Code changes

| # | Change | Note |
|---|--------|------|
| 1 | **Initializations** (`5.1` → "implement the initializations") — the whole §5.1 table: `normal(0,0.02)` on body `Linear`s + `nn.Embedding` tables, small `mask_token_embed`, residual tails ×`1/√(2·n_layers)`, scaled pos/bias embeds, **value head final layer ~1e-3**, policy head `0.02` + zero biases | learned policy temperature is *not* part of this; it's the immediate follow-up (§8) |
| 2 | **SSL loss → cosine** (`5.2.a` → YES): replace `smooth_l1(β=0.1)` on the normalized latents with `1 − cos(pred_norm, target_norm.detach())` (or MSE-on-normalized) | no smooth-L1, no `ssl_loss_weight` rebalance now |
| 3 | **Loss monitoring for weight calibration** (`5.2.e`): start reading the unscaled ssl/policy/value/perceptive losses to set meaningful `*_loss_weight` once cosine is in | monitoring only, no code changes|

### 6.2 Config-only knobs (no code touched)

- `encoder.num_heads`: 32 → 8/16 A/B (`5.3` → "CONFIG change, do not touch it").
- `encoder.num_layers` / `intermediate_size`: 16×256 → 12×384 A/B (`5.3` → "CONFIG Change").
- `data.encoding: 'lc0'` (history + repetition planes — the threefold-repeat fix, `5.5` → "config").
- `data.dataset_mix` experiments only (`5.5` → "all this is config changes, do not modify anything");
  `lichess_eval` is **off the table** (shown to decrease performance).

### 6.3 Validation protocol (10 k-step A/B harness, one factor at a time)

1. init on/off (same config);
2. cosine vs smooth-L1 (init already on);
3. `simplified` vs `lc0` encoding (init + cosine on);
4. head-count / depth-width config sweeps.

Decision metrics: puzzle Elo, Stockfish policy acc, WDL/qvalue MAE at 10 k, plus the unscaled loss
magnitudes from change 3 to calibrate weights. No collapse instrumentation needed (per `5.2.d`).

---

## 7. Implementation map

| Change | Where | Type |
|---|---|---|
| Init helper (body `Linear`s, `MHA.out_proj`, `FFN.linear2`, `mask_token_embed`, `nn.Embedding` tables, `ValueHead` last layer, `PolicyHead` proj + zero biases) | new `modeling/init.py`, called from `SSLChessModel` / `PredictorEmbedding` / `Embedding` / `CFCEncoder` constructors | code |
| Cosine SSL loss | `training/ssl.py` (replace the `smooth_l1` SSL loss only) | code |
| Unscaled loss logging | `training/ssl.py` (`*_unscaled` metrics already exist) | code (mostly done) |
| Head count / depth-width sweeps | `config/*.yaml` (`num_heads`, `num_layers`, `intermediate_size`) | config only |
| lc0 encoding | `config/*.yaml` (`data.encoding`) — data path already in `data/utils.py` | config only |
| Dataset mix | `config/*.yaml` (`data.dataset_mix`) | config only |

Guardrails for this iteration (explicit "do NOT change"):

- no smolgen / CLS-token / attention-geometry changes (`5.3` CLS row);
- no value head pooling change, no predictor architecture change (`5.3` predictor row);
- no move-level masking (`5.2.b`);
- no per-head LR / warmup sweep (`5.1` → "NOT RIGHT NOW");
- `encoders/cfc.py` may receive *init-only* touches, never architectural ones.

---

## 8. Ideas — deferred, rejected, or not kept this iteration

**Loss & SSL objective**
- Learned policy logit scale/temperature on `PolicyHead` — first follow-up after this iteration ("NOT YET, I will add it right after").
- Multi-scale lookahead curriculum ({2,4} → {2..10}) — NOT YET.
- Teacherless / true-future-target perceptive A/B — pending decision (§4.1).
- Rebalance `*_loss_weight` after cosine + monitoring land (`5.2.e`).

**Architecture**
- QK-norm before `scaled_dot_product_attention` (bf16 stability at small head dim) — undecided.
- Value pooling alternative to CLS: attention pooling, or flat `64h → 1` linear instead of pool+linear (CLS token itself incompatible with smolgen — do not change smolgen) (`5.3` CLS row).
- SwiGLU FFN — NOT YET.
- Hyperconnections — no at this scale; revisit at 50 M params.

**Data**
- `puzzles` mix weight (tactical sharpness) and `lichess_std` (human futures) mix weight — config-only when tried.
- Stratified sampling by |value − 0.5| / endgame tags — needs code.
- Policy target sharpening schedule 0.1 → 0.05 — needs code.
- Label smoothing 0.2 → 0.05–0.1 (hardcoded default in `SSLChessModel`) — needs code.
- Cache filtered T91 / kill startup remap — `_plans/speedups.md` §4.9.1.
- `lichess_eval` mix — **dropped**: shown to decrease performance, do not re-enable.

**Value**
- Turn `qvalue_loss_weight` on (0.3) + perceptive qvalue (already gated in the trainer).
- Draw-augmented value term `λ·max(0, d̂ − 0.1)` for endgames.
- Attention / flat value pooling (see architecture).

**Eval / deployment**
- Evaluate + save the EMA teacher (removes the student-only blind spot, §2.1/3.3).
- Draw-averse play-loop stopgap (penalize moves replaying a recent position).
- `play_mode: plan`: unroll top-k moves through the predictor, score with teacher heads, penalize draws — the actual payoff for the SSL latent.
- `sampled`-mode tournament play.

**Compute / comparison**
- Per-compute SSL-vs-PV baseline (SSL 75 k vs PV ~130 k) — SSL may already win per FLOP.
- Separate head/embed LR + longer warmup — NOT RIGHT NOW.