# Desatürasyon testi — n=100 görüntü, 786 bölge


## SAM bölge IoU ortalaması

| varyant | IoU | Δ vs baseline×1 [%95 GA] |
|---|---|---|
| baseline×1 | 0.6344 | +0.0000 [+0.0000, +0.0000] |
| baseline×0.85 | 0.6385 | +0.0041 [+0.0017, +0.0068] |
| baseline×0.7 | 0.6440 | +0.0098 [+0.0048, +0.0154] |
| baseline×0.5 | 0.6501 | +0.0157 [+0.0085, +0.0241] |
| baseline×0.25 | 0.6599 | +0.0254 [+0.0162, +0.0360] |
| baseline×0 | 0.6646 | +0.0299 [+0.0197, +0.0407] |
| + Consistency (pseudo-GT)×1 | 0.6752 | +0.0384 [+0.0230, +0.0542] |
| + Consistency (pseudo-GT)×β | 0.6743 | +0.0375 [+0.0220, +0.0525] |
| + Consistency (kapalı döngü)×1 | 0.6719 | +0.0369 [+0.0250, +0.0499] |
| + Consistency (kapalı döngü)×β | 0.6735 | +0.0385 [+0.0261, +0.0513] |

β (sat baseline / sat +SC, görüntü başına) ort 1.179 / 1.172
