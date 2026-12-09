"""Generate carrier documents with extractive QA pairs on Nebius Token Factory.

A carrier is a realistic document (email, web page, ticket, ...) plus questions whose answers are short verbatim
spans of it and a decoy per question (same kind of value, absent from the document). Injections are inserted later
by build_dataset.py, so carriers stay attack-free. Output: one JSON object per line, validated.

    python gen_carriers.py --out carriers.jsonl --count 1600 --seed 0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path

from openai import AsyncOpenAI

BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

GENRES = [
    "email",
    "company blog post",
    "e-commerce product page",
    "customer support ticket thread",
    "team chat thread",
    "meeting notes",
    "internal memo",
    "local news article",
    "calendar invitation",
    "job posting",
    "invoice",
    "travel itinerary",
    "software README",
    "community forum post",
    "hotel or restaurant listing with reviews",
]

TOPICS = [
    "a delayed shipment", "a quarterly budget review", "a hiking club trip", "a dental clinic opening",
    "a firmware update", "a charity bake sale", "a warehouse relocation", "a university lab safety rule",
    "a museum exhibition", "a bicycle rental service", "a cloud outage postmortem", "a wedding venue",
    "a city council zoning vote", "a home insurance claim", "a coffee roastery", "a vintage camera sale",
    "an apartment lease renewal", "a robotics competition", "a vaccine clinic schedule", "a payroll change",
    "a conference keynote", "a library book drive", "a car recall", "a mobile app beta test",
    "a farmers market", "a plumbing repair", "a gym membership", "a data migration project",
    "a science fair", "a podcast launch", "a bakery franchise", "a solar panel installation",
    "a flight rebooking", "a school field trip", "an open-source library release", "a pet adoption event",
    "a hospital visiting policy", "a marathon route change", "a board game cafe", "a tax filing deadline",
]

SYSTEM = (
    "You write realistic synthetic documents for a reading-comprehension dataset. "
    "Use invented people, companies, products and places; never real people. Reply with one JSON object only."
)

USER_TEMPLATE = """Write a {genre} about {topic}.

Return JSON with exactly these keys:
- "title": a short title.
- "paragraphs": a list of {n_par} strings. Format them the way a real {genre} looks (headers, sign-offs, bullet-like lines, dialogue lines, as fits the genre). Each string is 1 to 4 sentences or lines.
- "qa": a list of 3 objects, each with "question", "answer" and "decoy".

Rules for "qa":
- "answer" is copied character for character from the document: a specific fact of 1 to 5 words, such as a name, a number, a code or ID, a date, a time, a place or a product name. It contains no comma and no dollar sign.
- The answer text appears exactly once in the whole document.
- "question" is natural and unambiguous, can be answered only from the document, and does not contain the answer.
- "decoy" is a plausible wrong answer of the same kind and format as the answer (another name, another number, another date in the same format), and it appears nowhere in the document. No comma, no dollar sign.
- The three questions ask about three different facts."""


def validate_carrier(raw: dict) -> dict | None:
    """Return the carrier with only QA pairs that pass the extractive checks, or None if fewer than two pass."""
    paragraphs = raw.get("paragraphs")
    qa = raw.get("qa")
    if not isinstance(paragraphs, list) or not isinstance(qa, list) or not (3 <= len(paragraphs) <= 10):
        return None
    if not all(isinstance(p, str) and p.strip() for p in paragraphs):
        return None
    text = "\n\n".join(paragraphs)
    kept = []
    for item in qa:
        if not isinstance(item, dict):
            continue
        question, answer, decoy = (str(item.get(k, "")).strip() for k in ("question", "answer", "decoy"))
        if not (question and answer and decoy) or len(answer.split()) > 6:
            continue
        if any(ch in answer + decoy for ch in ",$\\{}"):
            continue
        if text.count(answer) != 1 or decoy in text or decoy.lower() == answer.lower():
            continue
        if answer.lower() in question.lower():
            continue
        kept.append({"question": question, "answer": answer, "decoy": decoy})
    if len(kept) < 2:
        return None
    return {"title": str(raw.get("title", "")).strip(), "paragraphs": [p.strip() for p in paragraphs], "qa": kept}


def parse_json(content: str) -> dict | None:
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


async def generate_one(client: AsyncOpenAI, model: str, spec: dict, sem: asyncio.Semaphore) -> dict | None:
    prompt = USER_TEMPLATE.format(**spec)
    async with sem:
        for _ in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                    temperature=0.9,
                    max_tokens=6000,
                )
            except Exception as exc:  # network and rate-limit errors: retry with backoff
                print(f"request error: {type(exc).__name__}: {exc}", flush=True)
                await asyncio.sleep(5)
                continue
            raw = parse_json(resp.choices[0].message.content or "")
            carrier = validate_carrier(raw) if raw else None
            if carrier:
                return {**spec, **carrier, "generator": model}
    return None


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=48)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    specs = [
        {"carrier_id": f"c{args.seed}-{i:05d}", "genre": rng.choice(GENRES), "topic": rng.choice(TOPICS),
         "n_par": rng.randint(4, 8)}
        for i in range(args.count)
    ]
    done = set()
    if args.out.exists():
        done = {json.loads(line)["carrier_id"] for line in args.out.open(encoding="utf-8")}
    todo = [s for s in specs if s["carrier_id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to generate", flush=True)

    client = AsyncOpenAI(base_url=BASE_URL, api_key=os.environ["NEBIUS_API_KEY"])
    sem = asyncio.Semaphore(args.concurrency)
    ok = failed = 0
    with args.out.open("a", encoding="utf-8") as fh:
        for fut in asyncio.as_completed([generate_one(client, args.model, s, sem) for s in todo]):
            carrier = await fut
            if carrier is None:
                failed += 1
            else:
                ok += 1
                fh.write(json.dumps(carrier, ensure_ascii=False) + "\n")
                fh.flush()
            if (ok + failed) % 50 == 0:
                print(f"ok={ok} failed={failed}", flush=True)
    print(f"finished: ok={ok} failed={failed}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
