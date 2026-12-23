#!/usr/bin/env bash
# B3 = B2 rerun (EXP.md §2/§3 recipe, unchanged) with the corrected tube-tokenizer
# init from PR #28. Runs Arm A -> C -> B (~10 h per arm on an RTX 4080).
#
# One-click:   bash scripts/run_b3.sh                       # seed 42, arms A C B
#              SEEDS="43 44" ARMS="A C" bash scripts/run_b3.sh   # Table 7e extra seeds
#              TAG=b4 ARMS=B bash scripts/run_b3.sh              # rerun B with trained image_head
#              TAG=b5 POS_EMBED=learned ARMS=A bash scripts/run_b3.sh   # learned pos ablation
#   TAG (default b3) prefixes every output below, so reruns never overwrite B3.
#   SEEDS / ARMS are space-separated; runs loop seed-major (A43, C43, A44, C44).
#   Detaches itself (setsid + nohup), so closing the terminal or the launching
#   Claude task does not stop it. Re-running it while it is alive is refused;
#   re-running after a crash/reboot skips arms whose checkpoint already exists.
#
# Watch:       tail -f logs/b3_experiment.log
# Status:      grep '===' logs/b3_experiment.log
# Stop:        kill -- -$(cat logs/b3.pid)
#
# Outputs:     models/b3_{a_video_only,c_interpolated,b_joint}.ckpt     (seed 42)
#              models/b3_{a_video_only,c_interpolated,b_joint}_s<N>.ckpt (other seeds)
#              logs/TubeViT/version_N per arm (recorded in the log)
#              logs/b3.done once every arm has finished
set -u

SEEDS="${SEEDS:-42}"
ARMS="${ARMS:-A C B}"
TAG="${TAG:-b3}"
POS_EMBED="${POS_EMBED:-sincos}"
for a in $ARMS; do
    [[ $a == A || $a == B || $a == C ]] || { echo "ARMS must be from: A B C (got '$a')"; exit 1; }
done
for s in $SEEDS; do
    [[ $s =~ ^[0-9]+$ ]] || { echo "SEEDS must be integers (got '$s')"; exit 1; }
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data/raw}"
LOG="$REPO_ROOT/logs/${TAG}_experiment.log"
PIDFILE="$REPO_ROOT/logs/$TAG.pid"
DONEFILE="$REPO_ROOT/logs/$TAG.done"
TRAIN_WEIGHT="tubevit_b_(a+iv)+(d+v)+(e+iv)+(f+v).pt"

cd "$REPO_ROOT" || exit 1
mkdir -p logs models

if [[ -z "${B3_DETACHED:-}" ]]; then
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "$TAG already running (pid $(cat "$PIDFILE")). tail -f $LOG"
        exit 1
    fi
    if pgrep -f "scripts/train.py" >/dev/null; then
        echo "Another scripts/train.py is running; refusing to share the GPU."
        exit 1
    fi
    SEEDS="$SEEDS" ARMS="$ARMS" TAG="$TAG" POS_EMBED="$POS_EMBED" B3_DETACHED=1 setsid nohup bash "$0" "$@" >>"$LOG" 2>&1 </dev/null &
    echo "$TAG started (pid $!, seeds: $SEEDS, arms: $ARMS). Log: $LOG"
    exit 0
fi

echo $$ >"$PIDFILE"
rm -f "$DONEFILE"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "=== $TAG start — seeds [$SEEDS], arms [$ARMS], pos [$POS_EMBED], commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- tubevit scripts/train.py scripts/convert_vit_weight.py || echo ' (dirty)') ==="

# Rebuild both weight files from the current code so no pre-fix file can slip in.
log "=== converting weights ==="
uv run python scripts/convert_vit_weight.py --pos-embed "$POS_EMBED" -o "weights_${TAG}_independent.pt" || { log "convert failed"; exit 1; }
uv run python scripts/convert_vit_weight.py --pos-embed "$POS_EMBED" --interpolated-kernels -o "weights_${TAG}_interpolated.pt" \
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
)

for seed in $SEEDS; do
    sfx=""
    [[ $seed == 42 ]] || sfx="_s$seed"  # seed 42 keeps the original B3 names
    for arm in $ARMS; do
        case $arm in
        A) run_arm "Arm A seed $seed" "${TAG}_a_video_only$sfx.ckpt" "weights_${TAG}_independent.pt" \
            "${COMMON_ARGS[@]}" --seed "$seed" ;;
        C) run_arm "Arm C seed $seed" "${TAG}_c_interpolated$sfx.ckpt" "weights_${TAG}_interpolated.pt" \
            "${COMMON_ARGS[@]}" --seed "$seed" --interpolated-kernels ;;
        B) run_arm "Arm B seed $seed" "${TAG}_b_joint$sfx.ckpt" "weights_${TAG}_independent.pt" \
            "${COMMON_ARGS[@]}" --seed "$seed" \
            --image-dataset-path "$DATA_ROOT/imagenette2-320" --image-num-classes 10 ;;
        esac
    done
done

# Leave the default-named weight file as the independent one (what train.py expects by default).
cp "weights_${TAG}_independent.pt" "$TRAIN_WEIGHT"
log "=== ALL RUNS COMPLETE ==="
date >"$DONEFILE"
rm -f "$PIDFILE"
