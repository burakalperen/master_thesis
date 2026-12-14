#!/bin/bash
# Oracle renk testi (14.12.2026), lokal (MPS, egitim yok): Zhang kontrol ciktisinda bolge rengini GT ortalamasina kaydir (yapi korunur / duz).
# Yalniz iki yeni modeli olcer; sonuclar 06_independent_segmentors JSON'larina eklenir. Ozet: summarize_zhang.py
set -o pipefail; cd /Users/burak.ayaz/Desktop/burak_ws/master
D=experiments/06_independent_segmentors; L=experiments/09_zhang_k1/logs; mkdir -p $L
export OLCUM_MODELLER='^Zhang kontrol \+ oracle'
echo "=== CDR $(date)";    python3 $D/cdr_model_olcum.py 300          > $L/cdr_oracle.log    2>&1 || echo "CDR EXIT $?"
echo "=== COCO $(date)";   python3 $D/coco_bolge_olcum.py 300         > $L/coco_oracle.log   2>&1 || echo "COCO EXIT $?"
echo "=== SAMM2F $(date)"; python3 $D/bagimsiz_segmentor_olcum.py 300 > $L/samm2f_oracle.log 2>&1 || echo "SAMM2F EXIT $?"
echo "=== BITTI $(date)"
