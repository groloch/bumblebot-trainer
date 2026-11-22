# 10m run

## Pre-training

The pre-training consists of supervised training on 10m T91 games. The pipeline contains ssl, label smoothing, layer dropout. We sample around 3 positions per game to do the pretraining on the 10m parameter scale.

## Post-training

We perform on and off policy distillation. To do that we train 8 experts fine-tuned with SFT on the same games:
- opening / middlegame / endgame: experts fine-tuned on the corresponding game phase. The game phase classification is from lichess source code.
- tactical / strategical: we split the T91 data on policy top probs criteria. We observed that the median top prob is around 0.6, so we split there. For the tactical expert, we also add positions from lichess puzzles dataset.
- losing / drawish / winning: we split the T91 data on value top prob criteria. We mark the positions with a losing top prob as losing, drawing top prob as drawish, and winning top prob as winning.

### Experts Evaluation

To verify the experts did not face catastrophic forgetting while being trained on a specific type of positions, we evaluate them on the same validation set as the base model. The results are reported in the table below.


We report the elo estimates of the base and expert models (standalone) against stockfish. The elo against stockfish were measured on 100 game pairs started from a 6-ply opening book. We also report the lichess puzzle elo, that were measured on our validation split of 100,000 puzzles.

| Model | Elo (vs stockfish) | $\Delta_{elo}$ vs base (stockfish) | Elo (puzzles) |  $\Delta_{elo}$ vs base (puzzles) |
|-------|-----|-----|-----|-----|
| Base  |  2538 +- 32 | - | 1652 +- 2 | - |
||||||
| Tactical expert |  <u>2438</u> +- 32 | <u>-100</u> | **2127** +- 2 | **+475** |
| Strategical expert |  2538 +- 32 | _0_ | <u>1328</u> +- 2 | <u>-324</u> |
||||||
| Opening expert | 2573 +- 32 | _35_ | 1612 +- 2 | -40 |
| Middlegame expert |  2570 +- 32 | _32_ | 1665 +- 2 | +13 |
| Endgame expert | 2575 +- 32 | _37_ | 1671 +- 2 | +19 |
||||||
| Losing expert | **2634** +- 32 | **96** | 1447 +- 2 | -205 |
| Drawish expert | 2491 +- 32 | -47 | 1668 +- 2 | +14 |
| Winning expert | 2488 +- 32 | -50 | 1833 +- 2 | +181 |
| **------------------------------------** | **--------------------** | **-------------------------** | **----------------** | **---------------------** |
| Activity experts | **2608** +- 32 | **70** | - | - |
| Game phase experts | 2543 +- 32 | _5_ | - | - |
| Evaluation experts | 2575 +- 32 | _37_ | - | - |
| -------|-----|-----|-----|-----|
| Activity and game phase experts | 2526 +- 32 | _-12_ | - | - |
| Activity and evaluation experts | 2581 +- 32 | _43_ | - | - |
| Game phase and evaluation experts | 2526 +- 32 | _-12_ | - | - |
| -------|-----|-----|-----|-----|
| All experts | 2552 +- 32 | _+14_ | - | - |

Among single experts and among expert groups (best and worst are indicated separately) : the best improvement is in bold, the worst degradation is underlined, not statistically significant differences are in italics.

For the significance of the elo differences, we are taking into account both measurements uncertainties using $\sigma=sqrt(\sigma_1^2 + \sigma_2^2)$, and for $\sigma_1=\sigma_2=32$, we get $\sigma=45$, which is the minimum elo difference we assume to be statistically significant.


We observe in this evaluation that the variance between runs against stockfish (different starting positions) is quite high (~70 elo). The dynamics of how each model compares to others remains the same, but the absolute elo values are not reliable. To