#!/usr/bin/env bash
# Runs inside the trainer job (hf_train.sh). Checkpoints go to the job's local disk, never through the bucket mount:
# the mount uploads in the background, drops what does not fit the account's private-storage quota without an error,
# does not carry renames, and is cut off when the job exits. Each checkpoint's resume adapter and small state are synced
# to the bucket as soon as the checkpoint is complete (trainer_state.json is written last); after training the final
# checkpoint is uploaded whole (optimizer shards aside) and verified before the job may exit.
#   env: TAG, BUCKET, CONFIG, OVERRIDES
set -uo pipefail
OUT=/tmp/injguard-out
LOG=/tmp/injguard-train.log  # outside OUT: Halo refuses a non-empty output_dir
DEST="hf://buckets/$BUCKET/injguard-train/$TAG"
mkdir -p "$OUT"

sync_light() {  # resume adapters + small state of every complete checkpoint, and the log
    for d in "$OUT"/checkpoint-*; do
        [ -f "$d/trainer_state.json" ] || continue
        hf buckets sync "$d" "$DEST/$(basename "$d")" --exclude "model-*.safetensors" --exclude "optimizer_shard_*" \
            --exclude ".tmp*" --format quiet >/dev/null 2>&1 || echo "[job] light sync of $(basename "$d") failed, retrying later"
    done
    hf buckets cp "$LOG" "$DEST/train.log" --format quiet >/dev/null 2>&1 || true
}

( while sleep 180; do sync_light; done ) &
SYNCER=$!

if [ "${UPLOAD_TEST:-0}" = 1 ]; then  # exercise the upload path on a small fake checkpoint, no training
    for step in 1 2; do
        d="$OUT/checkpoint-$step"
        mkdir -p "$d/resume_adapter"
        head -c 3000000 /dev/urandom > "$d/resume_adapter/adapter_model.safetensors"
        head -c 2000000 /dev/urandom > "$d/model-00001-of-00002.safetensors"
        head -c 2000000 /dev/urandom > "$d/model-00002-of-00002.safetensors"
        head -c 1000000 /dev/urandom > "$d/optimizer_shard_00000.pt"
        echo '{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}' \
            > "$d/model.safetensors.index.json"
        echo '{}' > "$d/trainer_state.json"
    done
    echo "fake training log" > "$LOG"
    sleep 200  # one background light-sync pass
    STATUS=0
else
    sed "s|SGLANG_URL|http://${HF_NETWORK_GROUP_PREFIX}sglang:30000|" "/injguard/configs/$CONFIG" > /tmp/run.yaml
    cd /workspace
    # shellcheck disable=SC2086
    PYTHONPATH=/workspace:/injguard torchrun --nproc_per_node=2 /injguard/train_injguard.py /tmp/run.yaml \
        --output_dir="$OUT" $OVERRIDES 2>&1 | tee "$LOG"
    STATUS=${PIPESTATUS[0]}
fi
kill "$SYNCER" 2>/dev/null
wait "$SYNCER" 2>/dev/null
sync_light

STEP=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -1)
FINAL="$OUT/checkpoint-$STEP"
if [ -z "$STEP" ] || [ ! -f "$FINAL/trainer_state.json" ]; then
    echo "[job] no complete checkpoint under $OUT (trainer exit $STATUS)"
    exit 1
fi
NAME=$(basename "$FINAL")
EXPECTED=$(python -c "import json,sys; print(len(set(json.load(open(sys.argv[1]))['weight_map'].values())))" \
    "$FINAL/model.safetensors.index.json")
for attempt in 1 2 3; do
    hf buckets sync "$FINAL" "$DEST/$NAME" --exclude "optimizer_shard_*" --exclude ".tmp*" --format quiet >/dev/null 2>&1
    LISTING=$(hf buckets ls "$BUCKET/injguard-train/$TAG/$NAME" -R 2>/dev/null)
    SHARDS=$(grep -c "model-[0-9]*-of-[0-9]*\.safetensors" <<< "$LISTING")
    ADAPTER=$(grep -c "resume_adapter/adapter_model.safetensors" <<< "$LISTING")
    echo "[job] upload attempt $attempt: $SHARDS/$EXPECTED model shards, adapter=$ADAPTER"
    if [ "$SHARDS" -eq "$EXPECTED" ] && [ "$ADAPTER" -eq 1 ]; then
        echo "[job] final checkpoint $NAME verified in $DEST/$NAME (trainer exit $STATUS)"
        exit "$STATUS"
    fi
done
echo "[job] final checkpoint upload could not be verified"
exit 1
