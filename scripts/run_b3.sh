#!/usr/bin/env bash
# B3 = B2 rerun (EXP.md §2/§3 recipe, unchanged) with the corrected tube-tokenizer
# init from PR #28. Runs Arm A -> C -> B (~29 h on an RTX 4080).
#
# One-click:   bash scripts/run_b3.sh
#   Detaches itself (setsid + nohup), so closing the terminal or the launching
#   Claude task does not stop it. Re-running it while it is alive is refused;
#   re-running after a crash/reboot skips arms whose checkpoint already exists.
#
# Watch:       tail -f logs/b3_experiment.log
# Status:      grep '===' logs/b3_experiment.log
# Stop:        kill -- -$(cat logs/b3.pid)
#
# Outputs:     models/b3_{a_video_only,c_interpolated,b_joint}.ckpt
#              logs/TubeViT/version_N per arm (recorded in the log)
#              logs/b3.done once every arm has finished
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data/raw}"
LOG="$REPO_ROOT/logs/b3_experiment.log"
PIDFILE="$REPO_ROOT/logs/b3.pid"
DONEFILE="$REPO_ROOT/logs/b3.done"
TRAIN_WEIGHT="tubevit_b_(a+iv)+(d+v)+(e+iv)+(f+v).pt"

cd "$REPO_ROOT" || exit 1
mkdir -p logs models

if [[ -z "${B3_DETACHED:-}" ]]; then
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "B3 already running (pid $(cat "$PIDFILE")). tail -f $LOG"
        exit 1
    fi
    if pgrep -f "scripts/train.py" >/dev/null; then
        echo "Another scripts/train.py is running; refusing to share the GPU."
        exit 1
    fi
    B3_DETACHED=1 setsid nohup bash "$0" "$@" >>"$LOG" 2>&1 </dev/null &
    echo "B3 started (pid $!). Log: $LOG"
    exit 0
fi

echo $$ >"$PIDFILE"
rm -f "$DONEFILE"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "=== B3 start — commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- tubevit scripts/train.py scripts/convert_vit_weight.py || echo ' (dirty)') ==="

# Rebuild both weight files from the current code so no pre-fix file can slip in.
log "=== converting weights ==="
uv run python scripts/convert_vit_weight.py -o weights_b3_independent.pt || { log "convert failed"; exit 1; }
uv run python scripts/convert_vit_weight.py --interpolated-kernels -o weights_b3_interpolated.pt \
    || { log "convert failed"; exit 1; }

latest_tb_version() { ls -d logs/TubeViT/version_* 2>/dev/null | sed 's/.*version_//' | sort -n | tail -1; }

run_arm() {
    local name=$1 ckpt=$2 weight=$3; shift 3
    if [[ -f "models/$ckpt" ]]; then
        log "=== $name skipped — models/$ckpt exists ==="
        return
    fi
    log "=== $name start ==="
    cp "$weight" "$TRAIN_WEIGHT"
    rm -f models/tubevit_ucf101.ckpt
    uv run python scripts/train.py "$@"
    local rc=$?
    local ver
    ver=$(latest_tb_version)
    if [[ $rc -eq 0 && -f models/tubevit_ucf101.ckpt ]]; then
        mv models/tubevit_ucf101.ckpt "models/$ckpt"
        log "=== $name done — models/$ckpt, logs/TubeViT/version_$ver ==="
    else
        log "=== $name FAILED (exit=$rc) — logs/TubeViT/version_$ver ==="
    fi
}

# Identical to B2 (EXP.md §2) for a like-for-like comparison.
COMMON_ARGS=(
    -r "$DATA_ROOT/UCF-101"
    -a "$DATA_ROOT/ucfTrainTestlist"
    -f 32 -s 16 -b 8 --accumulate-grad-batches 32
    --precision bf16-mixed
    --max-epochs 8
    --lr 5e-5 --weight-decay 0.001 --warmup-steps 200
    --dropout 0.1 --attention-dropout 0.1 --label-smoothing 0.1
    --num-workers 2
    --seed 42
)

run_arm "Arm A" b3_a_video_only.ckpt weights_b3_independent.pt "${COMMON_ARGS[@]}"
run_arm "Arm C" b3_c_interpolated.ckpt weights_b3_interpolated.pt "${COMMON_ARGS[@]}" --interpolated-kernels
run_arm "Arm B" b3_b_joint.ckpt weights_b3_independent.pt "${COMMON_ARGS[@]}" \
    --image-dataset-path "$DATA_ROOT/imagenette2-320" --image-num-classes 10

# Leave the default-named weight file as the independent one (what train.py expects by default).
cp weights_b3_independent.pt "$TRAIN_WEIGHT"
log "=== ALL RUNS COMPLETE ==="
date >"$DONEFILE"
rm -f "$PIDFILE"
