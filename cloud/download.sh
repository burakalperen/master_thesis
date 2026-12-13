#!/bin/bash
# RunPod volume'dan (S3 API) sonuclari lokale ceker: checkpoints/zhang, olcum JSON'lari, loglar. Pod kapaliyken de calisir.
# Kullanim: bash cloud/download.sh   (aws s3 sync; yalniz degisenler iner). Anahtar .runpod_env (ekrana yazilmaz).
set -o pipefail
cd /Users/burak.ayaz/Desktop/burak_ws/master
set -a; source .runpod_env; set +a
EP="--region ${RUNPOD_REGION:?} --endpoint-url ${RUNPOD_S3_ENDPOINT:?}"; B="s3://${RUNPOD_BUCKET:?}/master"   # degerler .runpod_env icinde
echo "=== checkpoints/zhang"; aws s3 sync $EP "$B/checkpoints/zhang" checkpoints/zhang --exclude "*_last.pt" --only-show-errors
echo "=== olcum json";       aws s3 sync $EP "$B/experiments/06_independent_segmentors" experiments/06_independent_segmentors --exclude "*" --include "*_sonuc*.json" --only-show-errors
echo "=== loglar";           aws s3 sync $EP "$B/experiments/08_local_series/log" experiments/08_local_series/log --exclude "*" --include "zhang_*.log" --include "*_k1.log" --only-show-errors
aws s3 cp $EP "$B/experiments/08_local_series/log_run_k1.txt" experiments/08_local_series/log_run_k1.txt --only-show-errors 2>/dev/null
echo "=== BITTI"; tail -3 experiments/08_local_series/log_run_k1.txt 2>/dev/null
