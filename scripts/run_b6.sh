#!/usr/bin/env bash
# B6: does fine-tuning help once the head is trained first? Arm A, learned pos, seed 42, 3 epochs.
#   head_first : head pre-trained on the frozen backbone (center_clip.py fit-head), LR 1e-5
#   control    : random head, LR 5e-5 (B5 recipe, shorter schedule)
# Needs weights_b5_independent.pt (convert_vit_weight.py --pos-embed learned) and weights_b6_head_first.pt.
#
# Start:  setsid nohup bash scripts/run_b6.sh >logs/b6_experiment.log 2>&1 </dev/null &
# Status: grep -E '===|centre-clip' logs/b6_experiment.log
# Stop:   kill -- -$(cat logs/b6.pid)
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
DATA_ROOT="${DATA_ROOT:-$PWD/data/raw}"
DATA_ARGS=(-r "$DATA_ROOT/UCF-101" -a "$DATA_ROOT/ucfTrainTestlist")
TRAIN_WEIGHT="tubevit_b_(a+iv)+(d+v)+(e+iv)+(f+v).pt"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

echo $$ >logs/b6.pid
trap 'rm -f logs/b6.pid' EXIT
log "=== b6 start — commit $(git rev-parse --short HEAD) ==="

run() {
    local name=$1 weight=$2 lr=$3 ver
    log "=== $name start (lr $lr, $weight) ==="
    cp "$weight" "$TRAIN_WEIGHT" || return 1
    rm -f models/tubevit_ucf101.ckpt
    uv run python scripts/train.py "${DATA_ARGS[@]}" -f 32 -s 16 -b 8 --accumulate-grad-batches 32 \
        --precision bf16-mixed --max-epochs 3 --lr "$lr" --weight-decay 0.001 --warmup-steps 200 \
        --dropout 0.1 --attention-dropout 0.1 --label-smoothing 0.1 --num-workers 2 --seed 42 \
        || { log "=== $name FAILED ==="; return 1; }
    ver=$(ls -d logs/TubeViT/version_* | sort -V | tail -1)
    mv models/tubevit_ucf101.ckpt "models/b6_$name.ckpt"
    log "=== $name done — models/b6_$name.ckpt, $ver ==="
    uv run python scripts/center_clip.py evaluate "${DATA_ARGS[@]}" "$ver"/checkpoints/best*.ckpt "models/b6_$name.ckpt"
}

run head_first weights_b6_head_first.pt 1e-5
run control weights_b5_independent.pt 5e-5

# Leave train.py's default weight as the fixed-sincos one.
cp weights_b4_independent.pt "$TRAIN_WEIGHT"
log "=== ALL RUNS COMPLETE ==="
