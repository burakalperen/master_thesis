# Gri-256 referansı (çözünürlük düzeltmesi) — n=100 görüntü

| metrik | gri-1024 (eski satır) | **gri-256 (doğru referans)** | baseline | +SC pseudo-GT | +SC kapalı döngü | baseline − gri-256 |
|---|---|---|---|---|---|---|
| SAM-IoU | 0.7681 | **0.6642** | 0.6344 | 0.6752 | 0.6719 | -0.0298 |
| M2F (hedef pseudo-GT) | 0.1582 | **0.1507** | 0.1490 | 0.1467 | 0.1493 | -0.0017 |
| M2F (hedef M2F@GT) | 0.8499 | **0.7969** | 0.7763 | 0.7816 | 0.7852 | -0.0206 |
| FastSAM nokta (pseudo-GT) | 0.3957 | **0.3539** | 0.3283 | 0.3253 | 0.3349 | -0.0255 |
| FastSAM nokta (FastSAM@GT) | 0.8212 | **0.6603** | 0.6576 | 0.6392 | 0.6460 | -0.0027 |
| FastSAM en-iyi-örtüşen | 0.5972 | **0.5336** | 0.5052 | 0.4910 | 0.5041 | -0.0284 |
