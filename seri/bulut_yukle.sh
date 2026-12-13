#!/bin/bash
# RunPod network volume'a (EU-RO-1, bucket w1gmo6dodh) proje verisini S3 API ile yukler. Anahtar: .runpod_env (ekrana yazilmaz).
# Kullanim: bash seri/bulut_yukle.sh   (idempotent: aws s3 sync yalniz degisenleri gonderir)
set -o pipefail
cd /Users/burak.ayaz/Desktop/burak_ws/master
set -a; source .runpod_env; set +a
EP="--region eu-ro-1 --endpoint-url https://s3api-eu-ro-1.runpod.io"; B="s3://w1gmo6dodh/master"
sync() { echo "=== $1 $(date +%H:%M:%S)"; aws s3 sync $EP "$1" "$B/$1" --only-show-errors "${@:2}"; }
sync dataset --exclude "*/sam_gray_edges/*"
sync checkpoints --exclude "sam_lora_gray_epoch*" --include "sam_lora_gray_epoch7.pth" --exclude "zhang/*smoke*"
aws s3 cp $EP sam_vit_b_01ec64.pth "$B/sam_vit_b_01ec64.pth" --only-show-errors
aws s3 cp $EP raw_dataset/annotations_dl/annotations/instances_val2017.json "$B/raw_dataset/annotations_dl/annotations/instances_val2017.json" --only-show-errors
sync seri --exclude "yedek/*" --exclude "log/*"
sync meeting5/bagimsiz_segmentor
sync meeting2 --exclude "*.png" --exclude "*.pdf"
sync meeting4/ext
sync utils
sync bulut
sync rapor --exclude "*.pdf" --exclude "fig/*"
for f in CLAUDE.md README.md PROGRESS.md to-do.md general_plan.md; do aws s3 cp $EP "$f" "$B/$f" --only-show-errors; done
echo "=== BITTI $(date +%H:%M:%S)"
aws s3 ls $EP "$B/" 
