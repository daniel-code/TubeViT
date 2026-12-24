#!/usr/bin/env bash
# B7: Table 5 / 7e with learned pos and the B6 control recipe (LR 5e-5, 3 epochs, seed 42).
# Arm A is the B6 control run (logs/TubeViT/version_23); this runs B (joint) and C (interpolated).
# Every arm starts from the same random head: C's weight file takes it from weights_b5_independent.pt.
#
# Start:  setsid nohup bash scripts/run_b7.sh >logs/b7_experiment.log 2>&1 </dev/null &
# Status: grep -E '===|centre-clip' logs/b7_experiment.log
# Stop:   kill -- -$(cat logs/b7.pid)
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
DATA_ROOT="${DATA_ROOT:-$PWD/data/raw}"
DATA_ARGS=(-r "$DATA_ROOT/UCF-101" -a "$DATA_ROOT/ucfTrainTestlist")
TRAIN_WEIGHT="tubevit_b_(a+iv)+(d+v)+(e+iv)+(f+v).pt"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

echo $$ >logs/b7.pid
trap 'rm -f logs/b7.pid' EXIT
log "=== b7 start — commit $(git rev-parse --short HEAD) ==="

uv run python scripts/convert_vit_weight.py --pos-embed learned --interpolated-kernels \
    -o weights_b7_interpolated.pt || exit 1
uv run python - <<'PY' || exit 1
import torch

shared = torch.load("weights_b5_independent.pt")
weights = torch.load("weights_b7_interpolated.pt")
for key in weights:
    if key.startswith(("heads.", "attention_pooling.")):
        weights[key] = shared[key]
torch.save(weights, "weights_b7_interpolated.pt")
PY

run() {
    local name=$1 weight=$2 ver
    shift 2
    log "=== $name start ($weight) ==="
    cp "$weight" "$TRAIN_WEIGHT" || return 1
    rm -f models/tubevit_ucf101.ckpt
    uv run python scripts/train.py "${DATA_ARGS[@]}" -f 32 -s 16 -b 8 --accumulate-grad-batches 32 \
        --precision bf16-mixed --max-epochs 3 --lr 5e-5 --weight-decay 0.001 --warmup-steps 200 \
        --dropout 0.1 --attention-dropout 0.1 --label-smoothing 0.1 --num-workers 2 --seed 42 "$@" \
        || { log "=== $name FAILED ==="; return 1; }
    ver=$(ls -d logs/TubeViT/version_* | sort -V | tail -1)
    mv models/tubevit_ucf101.ckpt "models/b7_$name.ckpt"
    log "=== $name done — models/b7_$name.ckpt, $ver ==="
    uv run python scripts/center_clip.py evaluate "${DATA_ARGS[@]}" "$ver"/checkpoints/best*.ckpt "models/b7_$name.ckpt"
}

run b_joint weights_b5_independent.pt --image-dataset-path "$DATA_ROOT/imagenette2-320" --image-num-classes 10
run c_interpolated weights_b7_interpolated.pt --interpolated-kernels

# Leave train.py's default weight as the fixed-sincos one.
cp weights_b4_independent.pt "$TRAIN_WEIGHT"
log "=== ALL RUNS COMPLETE ==="
