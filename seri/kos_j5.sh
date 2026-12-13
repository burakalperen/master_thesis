#!/bin/bash
# J5 (09.12.2026) — RegionUNet'i oracle olmayan haritayla tekrar: bolge haritasi = LoRA gri-SAM AMG (gri giris).
# Adimlar idempotent: harita uretimi var olani atlar, tamamlanmis egitim atlanir, olcum yalniz eksik modelleri hesaplar.
set -o pipefail
cd /Users/burak.ayaz/Desktop/burak_ws/master
D=meeting5/bagimsiz_segmentor; L=seri/log; mkdir -p $L
echo "=== HARITA val $(date)";   python3 seri/gri_harita.py val 300  > $L/harita_val.log   2>&1 || { echo "HARITA val EXIT $?"; exit 1; }
echo "=== HARITA train $(date)"; python3 seri/gri_harita.py train    > $L/harita_train.log 2>&1 || { echo "HARITA train EXIT $?"; exit 1; }
tail -1 $L/harita_train.log
run() { echo "=== EGIT $1 $(date)"; python3 seri/egit.py --tag "$1" --arch "$2" --loss "$3" --lam "$4" --mask_dir masks_gray_lora > $L/egit_$1.log 2>&1 || { echo "EGIT $1 EXIT $?"; exit 1; }; tail -1 $L/egit_$1.log; }
run region_mse_gri       region mse   0
run region_bolge_l1_gri  region bolge 1
echo "=== CDR $(date)";    python3 $D/cdr_model_olcum.py 300           > $L/cdr_j5.log    2>&1 || echo "CDR EXIT $?"
echo "=== COCO $(date)";   python3 $D/coco_bolge_olcum.py 300          > $L/coco_j5.log   2>&1 || echo "COCO EXIT $?"
echo "=== SAMM2F $(date)"; python3 $D/bagimsiz_segmentor_olcum.py 300  > $L/samm2f_j5.log 2>&1 || echo "SAMM2F EXIT $?"
echo "=== ISTAT $(date)"; python3 $D/cdr_model_istatistik.py >/dev/null; python3 $D/coco_bolge_istatistik.py >/dev/null; python3 $D/tam_tasarim_istatistik.py >/dev/null
python3 seri/ozet.py > /dev/null && echo "=== OZET seri/ozet.md"
echo "=== BITTI $(date)"
