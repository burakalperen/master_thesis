#!/bin/bash
# RunPod network volume'a proje verisini S3 API ile yukler. Anahtar: .runpod_env (ekrana yazilmaz).
# Kullanim: bash cloud/upload.sh   (idempotent: aws s3 sync yalniz degisenleri gonderir)
set -o pipefail
cd /Users/burak.ayaz/Desktop/burak_ws/master
set -a; source .runpod_env; set +a
EP="--region ${RUNPOD_REGION:?} --endpoint-url ${RUNPOD_S3_ENDPOINT:?}"; B="s3://${RUNPOD_BUCKET:?}/master"   # degerler .runpod_env icinde
sync() { echo "=== $1 $(date +%H:%M:%S)"; aws s3 sync $EP "$1" "$B/$1" --only-show-errors "${@:2}"; }
sync dataset --exclude "*/sam_gray_edges/*"
sync checkpoints --exclude "sam_lora_gray_epoch*" --include "sam_lora_gray_epoch7.pth" --exclude "zhang/*smoke*" --exclude "*_last.pt"
aws s3 cp $EP sam_vit_b_01ec64.pth "$B/sam_vit_b_01ec64.pth" --only-show-errors
aws s3 cp $EP raw_dataset/annotations_dl/annotations/instances_val2017.json "$B/raw_dataset/annotations_dl/annotations/instances_val2017.json" --only-show-errors
sync experiments --exclude "*.png" --exclude "*.jpg" --exclude "*.pdf" --exclude "*.docx" --exclude "*/log/*" --exclude "*/backup/*" --exclude "*/smoke_bs/*" --exclude "*.pt" --exclude "*/zhang_cikti/*"
sync src
sync cloud
for f in CLAUDE.md README.md PROGRESS.md TODO.md EXPERIMENT_LOG.md; do aws s3 cp $EP "$f" "$B/$f" --only-show-errors; done
echo "=== BITTI $(date +%H:%M:%S)"
aws s3 ls $EP "$B/" 
