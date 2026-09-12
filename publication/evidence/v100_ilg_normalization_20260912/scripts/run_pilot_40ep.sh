#!/bin/bash
# 40-epoch pilot without early stopping for the four-vertex pairs that failed on every canonical ILG-3-GNN seed
# (372, 373, 375). Everything else is the canonical ILG harness setting: Adam lr 1e-4 / wd 1e-4, ReduceLROnPlateau,
# 32-graph batches, width 16, 5 layers, sin(5x), FP64. T^2 is also recorded after epochs 1, 2, 5, 10 and 20.
set -u
cd /root/autodl-tmp/brec-canonical
DIR=results/pilot-ilg-40ep
OUT=$DIR/jointilg3
LANES=4  # a 945-vertex cell peaks at 5.3 GiB with micro-batch 2
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date +%H:%M:%S)] $*" >> "$DIR/pilot.log"; }

run() {
    local pair=$1 seed=$2
    /root/miniconda3/bin/python brec_canonical_ilg.py --depth 1 --seed "$seed" --frequency 5 --dtype float64 \
        --checkpoint-layers --micro-batch 2 --epochs 40 --no-early-stop --eval-epochs 1 2 5 10 20 \
        --pairs "$pair" --out "$OUT/seed$seed-pair$pair.jsonl" > "$OUT/seed$seed-pair$pair.log" 2>&1
    log "finished pair=$pair seed=$seed rc=$?"
}

log "start: pairs 372 373 375 x seeds 100 200, $LANES lanes"
for cell in "372 100" "373 100" "375 100" "372 200" "373 200" "375 200"; do
    while [ "$(jobs -rp | wc -l)" -ge "$LANES" ]; do sleep 30; done
    run $cell &
    log "launched pair seed = $cell"
    sleep 10
done
wait
log "DONE: pilot-ilg-40ep"
