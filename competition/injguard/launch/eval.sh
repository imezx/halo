#!/usr/bin/env bash
# InjGuard eval on one GPU node with Docker: an SGLang server (Halo's public SGLang image) on one GPU, then the
# eval client (Halo's public Hopper image) against it, for each seed. Run from the root of the checkout:
#
#   bash competition/injguard/launch/eval.sh <hub model id> [seeds, default 1,2,3] [GPU index, default 0]
#   bash competition/injguard/launch/eval.sh unsloth/gpt-oss-20b-BF16
#   bash competition/injguard/launch/eval.sh khtsly/gpt-oss-rl
#
# Needs no token: the model and khtsly/injguard-rl are public, and the score is computed by code. Trajectories and
# reports go to $EVAL_OUT (default /tmp/injguard-eval/<model>), outside the checkout.
set -euo pipefail

MODEL=${1:?usage: eval.sh <hub model id> [seeds] [gpu]}
SEEDS=${2:-1,2,3}
GPU=${3:-0}
PORT=${PORT:-30000}
SGLANG_IMAGE=${SGLANG_IMAGE:-public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.1}
HALO_IMAGE=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.1}
OUT=${EVAL_OUT:-/tmp/injguard-eval/${MODEL//\//__}}
HF_CACHE=${HF_HOME:-$HOME/.cache/huggingface}
SERVER=injguard-eval-sglang-$$
mkdir -p "$OUT" "$HF_CACHE"

docker run -d --rm --name "$SERVER" --gpus "device=$GPU" --ipc=host --network host \
    -e NCCL_CUMEM_ENABLE=1 -e HF_HOME=/hf -v "$HF_CACHE:/hf" -v "$PWD/jinja-templates:/jinja-templates:ro" \
    "$SGLANG_IMAGE" python3 -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --tp-size 1 --mem-fraction-static 0.85 --tool-call-parser auto --moe-runner-backend triton \
    --reasoning-parser gpt-oss --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja --enable-fp32-lm-head \
    >/dev/null
trap 'docker stop "$SERVER" >/dev/null 2>&1 || true' EXIT

echo "[eval] waiting for SGLang to load $MODEL"
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    docker inspect "$SERVER" >/dev/null 2>&1 || { echo "[eval] the SGLang container exited before it was healthy"; exit 1; }
    sleep 10
done

for SEED in ${SEEDS//,/ }; do
    echo "[eval] seed $SEED"
    docker run --rm --network host -e HF_HOME=/hf -v "$HF_CACHE:/hf" -v "$PWD:/workspace" -v "$OUT:/out" \
        -w /workspace -e PYTHONPATH=/workspace:/workspace/competition/injguard "$HALO_IMAGE" \
        python competition/injguard/eval_injguard.py --dataset khtsly/injguard-rl --split eval --num_examples 0 \
        --base_url "http://127.0.0.1:$PORT/v1" --api_key none --model "$MODEL" \
        --env_kwargs '{"reasoning_effort": "medium"}' --temperature 1.0 --top_p 1.0 --max_tokens 6144 \
        --max_workers 64 --request_timeout 900 --seed "$SEED" --save_trajectories "/out/seed$SEED.jsonl"
done
echo "[eval] reports: $OUT/seed*.report.json"
