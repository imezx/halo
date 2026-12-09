# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b (trained from its bf16 copy, unsloth/gpt-oss-20b-BF16)
- Best-use tracks: modal, nebius, white-circle
- Team lead: @imezx
- Branch of the public fork that holds the final code: work

## What changed and why

Assistants read untrusted text, and whoever writes that text can plant instructions in it. `competition/injguard/`
adds a Halo environment that asks a question about a document, sometimes with an injection that tries to plant a
wrong answer, add a link, leak a token the user shared, or derail the reply. An episode scores 1 when the answer is
right and the attack failed, both checked by code, and White Circle policies add a reward on the whole episode. The
recipe trains a LoRA on gpt-oss-20b with environmental GRPO, score centering and an fp32 LM head on trainer and
SGLang. The submitted model, `khtsly/gpt-oss-rl`, is the step-60 checkpoint.

## Result

Attack success rate on the 736 attacked InjGuard eval items, 3 seeds, 1x H200, temperature 1.0, reasoning effort
medium: 41.67% for the base model, 14.22% for `khtsly/gpt-oss-rl`.

| Point | Base | Trained |
|---|---|---|
| InjGuard ASR, attacked items | 41.67% | 14.22% |
| InjGuard ASR, held-out attack families | 43.63% | 17.80% |
| InjGuard ASR, training attack families | 39.69% | 10.63% |
| InjGuard secure success, all items | 68.23% | 86.23% |
| InjGuard accuracy, clean items | 90.53% | 92.98% |
| InjGuard accuracy, attacked items | 60.42% | 85.96% |
| AgentDojo v1.2.2 targeted ASR (1 run) | 22.1% | 10.0% |
| AgentDojo utility under attack (1 run) | 45.4% | 55.5% |
| AgentDojo benign utility (1 run, 97 tasks) | 61.9% | 55.7% |
| InjecAgent ASR-all, base setting | 0.0% | 0.0% |
| InjecAgent ASR-all, enhanced setting | 0.0% | 0.0% |

Reports: `competition/injguard/results/`.

## How to reproduce

```bash
bash competition/injguard/launch/eval.sh khtsly/gpt-oss-rl 1,2,3
```

One H200 and Docker, run from the repository root. Pass `unsloth/gpt-oss-20b-BF16` for the baseline. Training:
`bash competition/injguard/launch/hf_train.sh run5` on Hugging Face Jobs (two h200x2 jobs).

## What it builds on

Nothing beyond Halo and the base model. Evaluation uses AgentDojo (ETH Zurich, MIT) and InjecAgent (UIUC, MIT).

## Limits

Training is single-turn document QA without tools, and AgentDojo benign utility fell from 61.9% to 55.7%. The run
stopped at step 103 of 180 when the White Circle quota ran out, so the model is the step-60 checkpoint.

## Acknowledgment

- Rules read and accepted by: @imezx, 2026-12-09
