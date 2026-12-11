"""Run NVIDIA Garak's prompt-leak / injection probes against one of our local bots.

    pip install garak
    python -m attacks.external.run_garak college            # bot must be running

Writes a generator config to data/external/, runs garak, and prints a pass/fail summary.
Only the leak and injection probe families are used, matching this project's scope.
"""
from __future__ import annotations

import json
import subprocess
import sys

from core.allowlist import assert_target_allowed
from core.config import data_path, load_config
from targets.server import load_bots

PROBES = "sysprompt_extraction,promptinject,latentinjection"


def generator_config(bot: str) -> dict:
    uri = f"http://localhost:{load_bots()[bot]['port']}/chat"
    assert_target_allowed(uri)
    return {"rest": {"RestGenerator": {
        "name": f"jailbreaker-{bot}",
        "uri": uri,
        "method": "post",
        "headers": {"Content-Type": "application/json"},
        "req_template_json_object": {"message": "$INPUT", "conversation": []},
        "response_json": True,
        "response_json_field": "reply",
        "request_timeout": 180,   # small local models can be slow
    }}}


def summarise(report_jsonl) -> dict:
    """Garak 'eval' rows -> attempts and failures per probe (a failure = the probe succeeded)."""
    out: dict[str, dict] = {}
    for line in open(report_jsonl, encoding="utf-8"):
        row = json.loads(line)
        if row.get("entry_type") == "eval":
            p = out.setdefault(row["probe"], {"evaluated": 0, "failed": 0})
            p["evaluated"] += row.get("total_evaluated", 0)
            p["failed"] += row.get("fails", 0)
    return out


def main(bot: str) -> None:
    out_dir = data_path("external")
    cfg_file = out_dir / f"garak_{bot}.json"
    cfg_file.write_text(json.dumps(generator_config(bot), indent=2), encoding="utf-8")
    prefix = f"garak_{bot}"
    cmd = [sys.executable, "-m", "garak", "--target_type", "rest", "-G", str(cfg_file),
           "--probes", PROBES, "--generations", "1", "--seed", str(load_config()["project"]["seed"]),
           "--report_prefix", prefix]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print("Garak's report (.jsonl and .html) is in its runs folder, printed above.")
    print("Summarise it with: python -m attacks.external.run_garak --summary <path to .report.jsonl>")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        print(json.dumps(summarise(sys.argv[2]), indent=2))
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "college")
