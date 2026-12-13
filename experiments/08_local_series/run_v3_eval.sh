#!/bin/bash
# v3 olcum zinciri (09.12.2026): full_v3grid / full_v3region checkpoint'leri icin CDR -> COCO -> SAM+M2F (kismi mod, yalniz eksik modeller) -> istatistik.
set -o pipefail
cd /Users/burak.ayaz/Desktop/burak_ws/master
D=experiments/06_independent_segmentors; L=experiments/08_local_series/log; mkdir -p $L
echo "=== CDR $(date)";    python3 $D/cdr_model_olcum.py 300           > $L/cdr_v3.log    2>&1 || echo "CDR EXIT $?"
echo "=== COCO $(date)";   python3 $D/coco_bolge_olcum.py 300          > $L/coco_v3.log   2>&1 || echo "COCO EXIT $?"
echo "=== SAMM2F $(date)"; python3 $D/bagimsiz_segmentor_olcum.py 300  > $L/samm2f_v3.log 2>&1 || echo "SAMM2F EXIT $?"
echo "=== ISTAT $(date)"; python3 $D/cdr_model_istatistik.py >/dev/null; python3 $D/coco_bolge_istatistik.py >/dev/null; python3 $D/tam_tasarim_istatistik.py >/dev/null
echo "=== BITTI $(date)"
