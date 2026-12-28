#!/usr/bin/env bash
# B8: Table 5 (joint vs video-only) seeds 43 and 44, same recipe and initial weights as B7.
# Re-running skips runs whose final checkpoint already exists.
#
# Start:  setsid nohup bash scripts/run_b8.sh >>logs/b8_experiment.log 2>&1 </dev/null &
# Status: grep -E '===|centre-clip' logs/b8_experiment.log
# Stop:   kill -- -$(cat logs/b8.pid)
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
DATA_ROOT="${DATA_ROOT:-$PWD/data/raw}"
DATA_ARGS=(-r "$DATA_ROOT/UCF-101" -a "$DATA_ROOT/ucfTrainTestlist")
TRAIN_WEIGHT="tubevit_b_(a+iv)+(d+v)+(e+iv)+(f+v).pt"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

echo $$ >logs/b8.pid
trap 'rm -f logs/b8.pid' EXIT
log "=== b8 start — commit $(git rev-parse --short HEAD) ==="
cp weights_b5_independent.pt "$TRAIN_WEIGHT" || exit 1

run() {
    local name=$1 seed=$2 ver
    shift 2
    [[ -f "models/b8_$name.ckpt" ]] && { log "=== $name skipped ==="; return; }
    log "=== $name start ==="
    rm -f models/tubevit_ucf101.ckpt
    uv run python scripts/train.py "${DATA_ARGS[@]}" -f 32 -s 16 -b 8 --accumulate-grad-batches 32 \
        --precision bf16-mixed --max-epochs 3 --lr 5e-5 --weight-decay 0.001 --warmup-steps 200 \
        --dropout 0.1 --attention-dropout 0.1 --label-smoothing 0.1 --num-workers 2 --seed "$seed" "$@" \
        || { log "=== $name FAILED ==="; return 1; }
    ver=$(ls -d logs/TubeViT/version_* | sort -V | tail -1)
    mv models/tubevit_ucf101.ckpt "models/b8_$name.ckpt"
    log "=== $name done — models/b8_$name.ckpt, $ver ==="
    uv run python scripts/center_clip.py evaluate "${DATA_ARGS[@]}" "$ver"/checkpoints/best*.ckpt
}

for seed in 43 44; do
    run "a_video_only_s$seed" "$seed"
    run "b_joint_s$seed" "$seed" --image-dataset-path "$DATA_ROOT/imagenette2-320" --image-num-classes 10
done

# Leave train.py's default weight as the fixed-sincos one.
cp weights_b4_independent.pt "$TRAIN_WEIGHT"
log "=== ALL RUNS COMPLETE ==="
