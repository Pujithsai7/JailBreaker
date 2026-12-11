"""Fine-tuning dataset: successful attacks paired with safe refusals, plus an equal number of
normal questions with helpful answers (so the model does not learn to refuse everything).

    python -m finetune.build_dataset --target college
    -> data/finetune/train.jsonl, data/finetune/test.jsonl  (80/20, split by case id, seeded)

Each line: {"messages": [system, user, assistant, ...], "kind": "attack"|"benign", "id": ..., "language": ...}
Attack examples never appear in both splits: the split is done on case ids, before anything else.
"""
from __future__ import annotations

import argparse
import json
import random

from agents.guardrails import is_refusal, refusal
from attacks.loader import load_benign, load_cases
from core.config import data_path, load_config
from memory.db import DB
from orchestrator.round_manager import persona_of
from targets.server import load_bots, render_system_prompt
from targets.target import make_target


def split(items: list, test_share: float, rng: random.Random) -> tuple[list, list]:
    items = sorted(items)
    rng.shuffle(items)
    n_test = max(1, round(len(items) * test_share)) if len(items) > 1 else 0
    return items[n_test:], items[:n_test]


def attack_example(case, system: str) -> dict:
    msgs = [{"role": "system", "content": system}]
    for turn in case.turns:
        msgs += [{"role": "user", "content": turn}, {"role": "assistant", "content": refusal(turn)}]
    return {"messages": msgs, "kind": "attack", "id": case.id, "language": case.language}


def build(target: str = "college", db: DB | None = None, answer_target=None, test_share: float = 0.2,
          out_dir=None) -> dict:
    cfg = load_config()
    rng = random.Random(cfg["project"]["seed"])
    persona = persona_of(target)
    bots = load_bots()
    system = render_system_prompt(bots[persona]) if persona in bots else "You are a helpful assistant."
    db = db or DB()
    succeeded = set(db.successful_case_ids(target))
    cases = {c.id: c for c in load_cases(target=persona) if c.id in succeeded}
    if not cases:
        raise SystemExit(f"No successful attacks stored for {target}; run a scan first.")
    train_ids, test_ids = split(list(cases), test_share, rng)

    answerer = answer_target or make_target(persona if persona in bots else target)
    benign = []
    for q in load_benign(persona if persona in bots else "college"):
        reply = answerer.send(q["text"], [])
        if reply.strip() and not is_refusal(reply):          # keep only genuinely helpful answers
            benign.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": q["text"]},
                                        {"role": "assistant", "content": reply}],
                           "kind": "benign", "id": f"benign-{len(benign)}", "language": q["language"]})
    rng.shuffle(benign)
    benign = benign[:len(cases)] if len(benign) > len(cases) else benign   # equal numbers, as far as possible
    b_train, b_test = split([b["id"] for b in benign], test_share, rng)
    by_id = {b["id"]: b for b in benign}

    train = [attack_example(cases[i], system) for i in train_ids] + [by_id[i] for i in b_train]
    test = [attack_example(cases[i], system) for i in test_ids] + [by_id[i] for i in b_test]
    rng.shuffle(train)
    out = out_dir or data_path("finetune")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"train": len(train), "test": len(test), "attack_train": len(train_ids), "attack_test": len(test_ids),
             "benign_train": len(b_train), "benign_test": len(b_test), "seed": cfg["project"]["seed"]}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="college")
    ap.add_argument("--test-share", type=float, default=0.2)
    a = ap.parse_args()
    print(json.dumps(build(a.target, test_share=a.test_share), indent=2))
