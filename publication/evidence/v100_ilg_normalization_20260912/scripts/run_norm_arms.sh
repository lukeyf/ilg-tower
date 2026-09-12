#!/bin/bash
# 10-epoch normalization comparison on the four-vertex pairs that separated on no canonical seed (372, 373, 375),
# seed 100. Arms follow the ilg-wl paper's placement: hidden LayerNorm removed, a parameter-free LayerNorm on the
# graph embedding, and both together. Everything else is the canonical setting, with early stopping off and T^2
# also recorded after epochs 1, 2 and 5. The paused 40-epoch pilot supplies the matching baseline readings.
set -u
cd /root/autodl-tmp/brec-canonical
DIR=results/norm-arms-10ep
LANES=4  # a 945-vertex cell peaks at 5.3 GiB with micro-batch 2
mkdir -p "$DIR"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date +%H:%M:%S)] $*" >> "$DIR/arms.log"; }

run() {
    local arm=$1 pair=$2 seed=$3
    shift 3
    local out="$DIR/$arm/jointilg3"
    mkdir -p "$out"
    /root/miniconda3/bin/python brec_canonical_ilg.py --depth 1 --seed "$seed" --frequency 5 --dtype float64 \
        --checkpoint-layers --micro-batch 2 --epochs 10 --no-early-stop --eval-epochs 1 2 5 "$@" \
        --pairs "$pair" --out "$out/seed$seed-pair$pair.jsonl" > "$out/seed$seed-pair$pair.log" 2>&1
    log "finished arm=$arm pair=$pair seed=$seed rc=$?"
}

ARMS=("both:--hidden-norm none --output-layernorm" "hidden-none:--hidden-norm none" "output-ln:--output-layernorm")
log "start: arms both, hidden-none, output-ln x pairs 372 373 375, seed 100, 10 epochs, $LANES lanes"
for entry in "${ARMS[@]}"; do
    name=${entry%%:*}
    flags=${entry#*:}
    for pair in 372 373 375; do
        while [ "$(jobs -rp | wc -l)" -ge "$LANES" ]; do sleep 20; done
        run "$name" "$pair" 100 $flags &
        log "launched arm=$name pair=$pair"
        sleep 8
    done
done
wait
log "DONE: norm-arms-10ep"
