#!/usr/bin/env bash
# InjGuard environmental GRPO on Hugging Face Jobs: the SGLang rollout server (h200x2, TP=2) and the trainer (h200x2,
# DP=2) in one network group. Run from the repository root with HF_TOKEN and WHITECIRCLE_API_KEY exported. Checkpoints
# and logs land in the bucket under injguard-train/<tag>/. Cancel the server job when the trainer ends.
#   bash competition/injguard/launch/hf_train.sh <tag> [--key=value overrides for the trainer ...]
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: keep container paths as written
TAG=${1:?tag, e.g. run1}
shift
OVERRIDES=$*
BUCKET=${HALO_BUCKET:-khtsly/halo-runs}
GROUP="injguard-train-$TAG"
CONFIG=gptoss-20b-injguard-lora-sglang.yaml
TIMEOUT=${TIMEOUT:-6h}
DRY=${DRY_RUN:+--dry-run}
NCCL_ENV=(-e NCCL_CUMEM_ENABLE=1 -e NCCL_NET=Socket -e NCCL_IB_DISABLE=1)

hf jobs run --detach $DRY --name "injguard-sglang-$TAG" --flavor h200x2 --timeout "$TIMEOUT" \
    --network-group "$GROUP" --network-alias sglang --secrets HF_TOKEN "${NCCL_ENV[@]}" \
    -v ./jinja-templates:/jinja-templates:ro \
    public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.1 -- \
    python3 -m sglang.launch_server --model-path unsloth/gpt-oss-20b-BF16 --host 0.0.0.0 --port 30000 --tp-size 2 \
        --mem-fraction-static 0.85 --tool-call-parser auto --moe-runner-backend triton --reasoning-parser gpt-oss \
        --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja --enable-return-routed-experts \
        --enable-fp32-lm-head

hf jobs run --detach $DRY --name "injguard-trainer-$TAG" --flavor h200x2 --timeout "$TIMEOUT" \
    --network-group "$GROUP" --secrets HF_TOKEN --secrets WHITECIRCLE_API_KEY "${NCCL_ENV[@]}" \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e DIST_NCCL_TIMEOUT_MINUTES=60 -e HF_HOME=/root/hf \
    -e RAY_prestart_worker_first_driver=0 \
    -v ./competition/injguard:/injguard:ro -v "hf://buckets/$BUCKET:/outputs" \
    public.ecr.aws/whitecircle/halo:hopper-1.3.1 -- \
    bash -lc "set -o pipefail && mkdir -p /outputs/injguard-train && sed \"s|SGLANG_URL|http://\${HF_NETWORK_GROUP_PREFIX}sglang:30000|\" /injguard/configs/$CONFIG > /tmp/run.yaml \
        && cd /workspace && PYTHONPATH=/workspace:/injguard torchrun --nproc_per_node=2 /injguard/train_injguard.py \
        /tmp/run.yaml --output_dir=/outputs/injguard-train/$TAG $OVERRIDES 2>&1 | tee /outputs/injguard-train/$TAG.log"
