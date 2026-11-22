In this ablation, we measure different architecture choices for a <2m parameters model.

This is not a ssl ablation, purely architecture for small models. The models are bad at the game (high qvalue cpl, low puzzle elo), but the point is the metrics improvements from specific architectures choices. This study doesn't evaluate the ability of those choices to scale to bigger models.

Here is a breakdown of hyperparameters chosen for this study

| Parameter name | Value | Comment |
| --- | --- | --- |
| steps | 10,000 |
| batch size | 256 |
| peak lr | 6e-4 |
| warmup steps | 300 | linear warmup |
| frac | 0.7 | lr decay starts at 70% of training (7k steps) |
| min ratio | 0.01 | lr decays to 1% of peak lr (cosine scheduling) |
| weight decay | 1e-5 | for Adamw + Muon |
| optimizer hyperparams | default | for Muon, the lr is set to have same magnitude than adamw |
| gradient clipping | 2.0 |
| policy loss weight | 1.0 | A label smoothing of 0.2 is applied |
| value loss weight | 0.1 |
| scalar value loss weight | 0.1 | The scalar value loss is computed with $w-l$ instead of a separate head |
| max layer dropout | 0.4 | Same schedule as in the _Don't drop dropout_ paper |

Unless stated otherwise, all values shown apply.



All metrics in the table below are measured on a 500-games validation split from the T91 dataset, and for puzzles on a 100k puzzles validation split from the Lichess Puzzles Dataset (reported elo are from a bayeselo inference and are at a +- 2 confidence).

| Model name | Run ID | Parameters | Top-1 policy accuracy ↑ | Top-3 policy accuracy ↑ | WDL loss ↓ | Scalar value MAE ↓ | Scalar value CPL ↓ | Puzzle elo ↑ | Comments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (custom arch) | 2 | 1.93m | 40.91 | 69.54 | 0.6155 | 0.1576 | 120.9 | 1254 | This is the starting point: BT4-like with attention value head, learned positional embedding, custom embedding layer, qknorm, learned policy temperature. |
| BERT baseline | 5 | 1.24m | 30.97 | 56.56 | 0.6955 | 0.2070 | 159.1 | 804 | Custom embedding layer, default BERT from the transformers library backbone. Attention value head and learned policy temperature |
| BT4 baseline | 0 | 5.06m | 40.18 | 69.09 | 0.6264 | 0.1650 | 126.4 | 1219 | RMSNorm |
| + policy temp | 1 | 5.06m | 39.90 | 68.63 | 0.6323 | 0.1691 | 129.6 | 1244 | learned policy temp |
| + attn value head | 3 | 5.08m | 39.63 | 68.04 | 0.6307 | 0.1684 | 129.1 | 1206 | Big loss spike at 6.6k steps
| smolgen replaced by shortconv | 4 | 4.68m | 37.11 | 64.85 | 0.6492 | 0.1804 | 137.7 | 1085 | 3x3 conv on chunked qkv |
| no shortconv | 6 | 4.65m | 36.98 | 64.86 | 0.6478 | 0.1806 | 137.7 | 1074 | simple qk norm attention |
| simplified embedding | 8 | 1.41m | 37.53 | 65.73 | 0.6396 | 0.1741 | 133.2 | 1112 | one less ffn, embedding layer is very simple |
| rope+epsq | 7 | 1.41m | 36.19 | 64.11 | 0.6466 | 0.1791 | 136.2 | 1064 | Rope frequency adapted to ctx=64, epsquare info given to the model |
| +legal embeddings | 9 | 1.42m | 34.06 | 61.03 | 0.6636 | 0.1906 | 145.5 | 981 | Rope freq reverted |
| +short conv | 10 | 1.44m | 36.56 | 64.73 | 0.6487 | 0.1802 | 137.6 | 1054 | legal embeddings discarded |
| + smolgen | 11 | 1.87m | 38.62 | 66.94 | 0.6398 | 0.1748 | 133.5 | 1148 |
| additive short conv | 12 | 1.44m | 36.32 | 64.31 | 0.6456 | 0.1792 | 136.7 | 1080 |
| back to pre-ffn, additive short conv + smolgen | 17 | 1.94m | 40.78 | 69.23 | 0.6196 | 0.1612 | 123.8 | 1237 |
| - shortconv | 18 | 1.91m | 40.79 | 69.31 | 0.6191 | 0.1607 | 122.8 | 1259 |
| - swiglu | 20 | 1.94m | 40.15 | 68.81 | 0.6233 | 0.1637 | 125.7 | 1244 |
| +swiglu-attn value head | 13 | 1.89m | 40.48 | 69.40 | 0.6201 | 0.1609 | 123.2 | 1259 |
| custom smolgen (h only) | 19 | 2.64m | 40.48 | 69.29 | 0.6208 | 0.1615 | 124.2 | 1257 |
| custom smolgen (l+h) | 16 | 3.18m | 41.09 | 70.05 | 0.6175 | 0.1593 | 122.5 | 1281 | Custom smolgen: removing history from embeddings and adding it to smolgen mask selection |
| +attn value head | 21 | 3.20m | 40.67 | 69.47 | 0.6178 | 0.1603 | 123.3 | 1253 | Attn value head is repeatedly not convincing. |
| +lc0 value head | 22 | 3.43m | 41.32 | 69.98 | 0.6142 | 0.1570 | 121.2 | 1262 | First run convincingly better than baseline. |
| -pre ffn | 23 | 3.37m | 40.43 | 69.07 | 0.6197 | 0.1617 | 124.4 | 1261 | With less constraint on the embedding, testing pre-ffn |
| + reorder layers | 25 | 3.37m | 40.28 | 69.19 | 0.6206 | 0.1620 | 124.2 | 1245 | This is for testing whether starting with a FFN was important, doesnt seem so |
| + swiglu pre-encoder | 27 | 3.47m | 40.38 | 69.17 | 0.6173 | 0.1589 | 122.3 | 1260 | This is with re-ordering (by mistake) |
| no label smoothing | 28 | 3.43m | 40.78 | 69.25 | 0.6224 | 0.1628 | 125.4 | 1247 | This is with re-ordering, label smoothing seems to not affect direct performance |
| + swiglu pre-encoder | 29 | 3.47m | 41.17 | 69.67 | 0.6155 | 0.1580 | 121.7 | 1279 | Comparable with no swiglu |
| - learnt posembd + lnorm | 30 | 3.46m | 40.98 | 69.85 | 0.6181 | 0.1593 | 122.8 | 1274 |
| + learnt posembd | 31 | 3.47m | 40.75 | 69.58 | 0.6180 | 0.1593 | 122.6 | 1266 |

All the metrics in the table below are measured on the train set and are 100-steps averages of each over the last 100 steps of the training. Losses are measures before the scaling (loss weight).

| Model name | Parameters | policy accuracy | Top-3 policy accuracy | WDL loss | Scalar value MAE |
| --- | --- | --- | --- | --- | --- |
| Baseline (custom arch) | 1.93m | 0.4281 | 0.7250 | 0.7249 | 0.1853 |
| BERT baseline | 1.24m | 0.3014 | 0.5565 | 0.8266 | 0.2536 |
| BT4 baseline | 5.06m | 0.4268 | 0.7194 | 0.7391 | 0.1954 |
| + policy temp | 5.06m | 0.4214 | 0.7148 | 0.7400 | 0.1970 |
| + attn value head | 5.08m |