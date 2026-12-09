"""InjGuard eval on Modal: an SGLang server (1x H200, Halo's SGLang image) and the eval clients (CPU, Halo's hopper
image), one per seed. The server is reached through a Modal tunnel and refuses requests without a per-run API key; it
stops when every client is done. Each seed writes its trajectories and report to the Modal volume ``injguard-eval``.

    modal run competition/injguard/launch/modal_eval.py --model unsloth/gpt-oss-20b-BF16 --tag base --seeds 1,2,3
"""

import os
import secrets
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

INJGUARD = Path(__file__).resolve().parent.parent
REPO = INJGUARD.parent.parent
SGLANG_PORT = 30000

sglang_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.1")
    .entrypoint([])
    .add_local_dir(REPO / "jinja-templates", "/jinja-templates")
)
halo_image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1").add_local_dir(
    INJGUARD, "/injguard", ignore=["**/__pycache__/**"]
)
volume = modal.Volume.from_name("injguard-eval", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
app = modal.App("injguard-eval")


@app.function(image=sglang_image, gpu="H200", timeout=8 * 3600, secrets=[hf_secret])
def serve(model: str, api_key: str, run: str) -> None:
    state = modal.Dict.from_name(f"injguard-eval-{run}", create_if_missing=True)
    server = subprocess.Popen(
        ["python3", "-m", "sglang.launch_server", "--model-path", model, "--host", "0.0.0.0",
         "--port", str(SGLANG_PORT), "--tp-size", "1", "--mem-fraction-static", "0.85",
         "--tool-call-parser", "auto", "--moe-runner-backend", "triton", "--reasoning-parser", "gpt-oss",
         "--chat-template", "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja", "--enable-fp32-lm-head",
         "--api-key", api_key],
        env={**os.environ, "NCCL_CUMEM_ENABLE": "1"},
    )
    try:
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"SGLang exited with {server.returncode} before it was healthy")
            try:
                urllib.request.urlopen(f"http://localhost:{SGLANG_PORT}/health", timeout=5)
                break
            except Exception:
                time.sleep(10)
        with modal.forward(SGLANG_PORT) as tunnel:
            state["url"] = tunnel.url
            while not state.get("done", False):
                if server.poll() is not None:
                    raise RuntimeError(f"SGLang exited with {server.returncode} during the eval")
                time.sleep(20)
    finally:
        server.terminate()


@app.function(
    image=halo_image, cpu=8, memory=16384, timeout=8 * 3600, volumes={"/results": volume}, secrets=[hf_secret]
)
def evaluate(model: str, tag: str, seed: int, api_key: str, run: str) -> str:
    state = modal.Dict.from_name(f"injguard-eval-{run}", create_if_missing=True)
    deadline = time.monotonic() + 90 * 60
    while "url" not in state:
        if time.monotonic() > deadline:
            raise RuntimeError("the SGLang server published no URL within 90 minutes; see the serve function's logs")
        time.sleep(15)
    out = Path("/results") / tag
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python", "/injguard/eval_injguard.py", "--dataset", "khtsly/injguard-rl", "--split", "eval",
        "--num_examples", "0", "--base_url", f"{state['url']}/v1", "--api_key", api_key, "--model", model,
        "--env_kwargs", '{"reasoning_effort": "medium"}', "--temperature", "1.0", "--top_p", "1.0",
        "--max_tokens", "6144", "--max_workers", "64", "--request_timeout", "900", "--seed", str(seed),
        "--save_trajectories", f"{out}/seed{seed}.jsonl",
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, cwd="/workspace",
        env={**os.environ, "PYTHONPATH": "/workspace:/injguard"},
    )
    log = f"seed {seed} exit={result.returncode}\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
    (out / f"seed{seed}.log").write_text(log)
    volume.commit()
    return log


@app.local_entrypoint()
def main(model: str, tag: str, seeds: str = "1,2,3"):
    api_key = secrets.token_urlsafe(32)
    run = f"{tag}-{secrets.token_hex(4)}"
    state = modal.Dict.from_name(f"injguard-eval-{run}", create_if_missing=True)
    server = serve.spawn(model, api_key, run)
    try:
        for log in evaluate.starmap([(model, tag, int(s), api_key, run) for s in seeds.split(",")]):
            print(log)
    finally:
        state["done"] = True
        server.get(timeout=300)
        modal.Dict.objects.delete(f"injguard-eval-{run}")
