# G3 — Boundary-IoU vs bölge IoU: v2 − kontrol (3 seed, n=300 val görüntüsü, havuz n=900)

Sınır şeridi d = 0.02·hypot(h,w) (doz merdiveniyle aynı tanım). Her seed kendi yalnız-MSE kontrolüyle.

| metrik | seed 42 | seed 1 | seed 2 | ort ± std | havuz Δ [%95 GA] | p | Δ>0 % |
|---|---|---|---|---|---|---|---|
| bölge IoU (SC) | +0.0219 | +0.0101 | +0.0224 | +0.0182 ± 0.0070 | **+0.0182** [+0.0141, +0.0222] | 8.9e-23 | 66 |
| Boundary-IoU | +0.0231 | +0.0091 | +0.0220 | +0.0181 ± 0.0078 | **+0.0181** [+0.0139, +0.0223] | 4.2e-22 | 66 |

## Seviyeler (görüntü ortalaması)

| model | bölge IoU | Boundary-IoU |
|---|---|---|
| Gri giriş | 0.769 | 0.736 |
| GT-RGB | 0.825 | 0.796 |
| Tam tasarım, yalnız MSE | 0.631 | 0.590 |
| Tam tasarım + SC v2 (hedef GT) | 0.653 | 0.613 |
| Tam tasarım, yalnız MSE (seed 1) | 0.630 | 0.590 |
| Tam tasarım + SC v2 (seed 1) | 0.640 | 0.600 |
| Tam tasarım, yalnız MSE (seed 2) | 0.633 | 0.594 |
| Tam tasarım + SC v2 (seed 2) | 0.656 | 0.616 |

Bölge düzeyi Spearman(Δbölge IoU, ΔBoundary-IoU) = +0.95 (n=7044)
