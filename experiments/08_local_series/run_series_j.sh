#!/bin/bash
# Seri J — gece zinciri (09.12.2026). Her adim idempotent: tamamlanmis egitim atlanir, olcum yalniz eksik modelleri hesaplar.
set -o pipefail
cd /Users/burak.ayaz/Desktop/burak_ws/master
D=experiments/06_independent_segmentors; L=experiments/08_local_series/log; mkdir -p $L
run() { echo "=== EGIT $1 $(date)"; python3 experiments/08_local_series/train_unet.py --tag "$1" --arch "$2" --loss "$3" --lam "$4" > $L/egit_$1.log 2>&1 || { echo "EGIT $1 EXIT $?"; exit 1; }; tail -1 $L/egit_$1.log; }
# 2. bolge-ici tutarlilik (SAM yok), lambda taramasi (madde 4)
run nomask_bolge_l03  unet   bolge 0.3
run nomask_bolge_l1   unet   bolge 1
run nomask_bolge_l3   unet   bolge 3
# 3. VGG algisal kontrol
run nomask_vgg_l002   unet   vgg   0.02
# 1. bolge-kisitli ozellik enjeksiyonu (oracle pGT bolgeleri): kendi kontrolu + bolge loss'u
run region_mse        region mse   0
run region_bolge_l1   region bolge 1
# olcum: CDR (hizli) -> COCO insan maskesi -> SAM + M2F (kismi mod, yalniz yeni modeller)
echo "=== CDR $(date)";   python3 $D/cdr_model_olcum.py 300            > $L/cdr.log  2>&1 || echo "CDR EXIT $?"
echo "=== COCO $(date)";  python3 $D/coco_bolge_olcum.py 300           > $L/coco.log 2>&1 || echo "COCO EXIT $?"
echo "=== SAMM2F $(date)"; python3 $D/bagimsiz_segmentor_olcum.py 300  > $L/samm2f.log 2>&1 || echo "SAMM2F EXIT $?"
echo "=== ISTAT $(date)"; python3 $D/cdr_model_istatistik.py >/dev/null; python3 $D/coco_bolge_istatistik.py >/dev/null; python3 $D/tam_tasarim_istatistik.py >/dev/null
python3 experiments/08_local_series/summarize.py > /dev/null && echo "=== OZET experiments/08_local_series/summary.md"
echo "=== BITTI $(date)"
