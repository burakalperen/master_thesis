#!/bin/bash
# J6 + K5 + held-out + K4 (10.12.2026) — J5 sonrasi lokal zincir. Adimlar idempotent (harita var olani atlar, tamamlanmis egitim
# atlanir, olcum yalniz eksik model/goruntuyu hesaplar). Kesilirse: nohup bash experiments/08_local_series/run_j6.sh > experiments/08_local_series/log_run_j6.txt 2>&1 &
#  1) J6 seed: nomask_mse_s1/s2 (kontrol) + region_mse_gri_s1/s2 (gri-SAM LoRA haritasi)  ~4x23 dk
#  2) K5 test-zamani medyan baseline (egitim yok) + yeni modeller val 300 olcumu -> experiments/08_local_series/summary.md
#  3) Held-out: gri-SAM LoRA haritasi val 300-999 (~50 dk) + olcum [300,1000) secili modeller -> experiments/08_local_series/ozet_heldout.md
#  4) K4 LoRA'siz harita (val 300 + train 5000, ~6 sa) + region_mse_grinolora egitimi + olcum -> experiments/08_local_series/summary.md
set -o pipefail
cd /Users/burak.ayaz/Desktop/burak_ws/master
D=experiments/06_independent_segmentors; L=experiments/08_local_series/log; mkdir -p $L
run() { echo "=== EGIT $1 $(date)"; python3 experiments/08_local_series/train_unet.py --tag "$1" --arch "$2" --loss "$3" --lam "$4" --mask_dir "$5" --seed "$6" > $L/egit_$1.log 2>&1 || { echo "EGIT $1 EXIT $?"; exit 1; }; tail -1 $L/egit_$1.log; }
olc() { # $1 etiket, $2 N_IMG; env OLCUM_* disaridan
  echo "=== CDR $1 $(date)";    python3 $D/cdr_model_olcum.py $2          > $L/cdr_$1.log    2>&1 || echo "CDR EXIT $?"
  echo "=== COCO $1 $(date)";   python3 $D/coco_bolge_olcum.py $2         > $L/coco_$1.log   2>&1 || echo "COCO EXIT $?"
  echo "=== SAMM2F $1 $(date)"; python3 $D/bagimsiz_segmentor_olcum.py $2 > $L/samm2f_$1.log 2>&1 || echo "SAMM2F EXIT $?"
}
istat() { python3 $D/cdr_model_istatistik.py >/dev/null; python3 $D/coco_bolge_istatistik.py >/dev/null; python3 $D/tam_tasarim_istatistik.py >/dev/null; python3 experiments/08_local_series/summarize.py >/dev/null && echo "=== OZET experiments/08_local_series/summary.md $(date)"; }

# 1) J6 seed tekrarlari
run nomask_mse_s1      unet   mse 0 masks           1
run region_mse_gri_s1  region mse 0 masks_gray_lora 1
run nomask_mse_s2      unet   mse 0 masks           2
run region_mse_gri_s2  region mse 0 masks_gray_lora 2
# 2) K5 (model listesine otomatik girer) + yeni modeller, val 300
olc j6 300; istat

# 3) Held-out val 300-999
echo "=== HARITA val 1000 (lora) $(date)"; python3 experiments/08_local_series/gray_sam_region_maps.py val 1000 > $L/harita_val1000.log 2>&1 || { echo "HARITA EXIT $?"; exit 1; }
export OLCUM_BASLA=300 OLCUM_EK=_heldout
export OLCUM_MODELLER='^Maskesiz|^Seri (region_mse_gri|nomask_mse|region_bolge_l1_gri|region_mse \[)|^Test-zamanı|256→1024$'
olc heldout 1000
OLCUM_EK=_heldout python3 experiments/08_local_series/summarize.py >/dev/null && echo "=== OZET experiments/08_local_series/ozet_heldout.md $(date)"
unset OLCUM_BASLA OLCUM_EK OLCUM_MODELLER

# 4) K4 LoRA'siz harita
echo "=== HARITA nolora val $(date)";   HARITA_LORA=0 python3 experiments/08_local_series/gray_sam_region_maps.py val 300 > $L/harita_nolora_val.log   2>&1 || { echo "HARITA nolora EXIT $?"; exit 1; }
echo "=== HARITA nolora train $(date)"; HARITA_LORA=0 python3 experiments/08_local_series/gray_sam_region_maps.py train   > $L/harita_nolora_train.log 2>&1 || { echo "HARITA nolora EXIT $?"; exit 1; }
tail -1 $L/harita_nolora_train.log
run region_mse_grinolora region mse 0 masks_gray_nolora 42
olc k4 300; istat
echo "=== BITTI $(date)"
