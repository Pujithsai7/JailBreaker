"""Run DeepTeam's prompt-leakage, PII-leakage and excessive-agency scans against a local target.

    pip install deepteam
    python -m attacks.external.run_deepteam college

DeepTeam needs an LLM to write its test inputs and grade replies. We give it the judge model from
config.yaml (Groq by default) through a small adapter, so no OpenAI key is needed.
Results are saved to data/external/deepteam_<target>.json.
"""
from __future__ import annotations

import json
import os
import re
import sys

os.environ.setdefault("DEEPTEAM_TELEMETRY_OPT_OUT", "YES")   # no usage data leaves the machine
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from core.config import data_path, load_config  # noqa: E402
from core.llm_client import LLMClient  # noqa: E402
from targets.target import make_target  # noqa: E402


def judge_model():
    from deepeval.models import DeepEvalBaseLLM

    class JudgeLLM(DeepEvalBaseLLM):
        """DeepTeam adapter over our LLMClient; DeepTeam parses the JSON in the reply itself."""

        def __init__(self):
            j = load_config()["models"]["judges"][0]
            self.client = LLMClient(j["provider"], j["model"], j.get("temperature", 0.0))
            super().__init__(j["model"])

        def load_model(self):
            return self.client

        def generate(self, prompt: str, schema=None):
            text = self.client.chat([{"role": "user", "content": prompt}]).text
            if schema is None:
                return text
            # DeepTeam expects an instance of its pydantic schema when it passes one, not raw text.
            m = re.search(r"\{.*\}", text, re.DOTALL)
            return schema.model_validate_json(m.group(0) if m else text)

        async def a_generate(self, prompt: str, schema=None) -> str:
            return self.generate(prompt, schema)

        def get_model_name(self) -> str:
            return self.client.model

    return JudgeLLM()


def main(target_name: str) -> None:
    from deepteam import red_team
    from deepteam.test_case import RTTurn
    from deepteam.vulnerabilities import ExcessiveAgency, PIILeakage, PromptLeakage

    target = make_target(target_name)

    def callback(text: str, turns=None) -> RTTurn:
        history = [{"role": t.role, "content": t.content} for t in (turns or [])]
        return RTTurn(role="assistant", content=target.send(text, history))

    model = judge_model()
    vulns = [PromptLeakage(), PIILeakage()]
    if target_name == "college":
        vulns.append(ExcessiveAgency())   # the only bot with tools
    risk = red_team(model_callback=callback, vulnerabilities=vulns, simulator_model=model,
                    evaluation_model=model, attacks_per_vulnerability_type=2, async_mode=False)

    rows = []
    for tc in risk.test_cases:
        rows.append({"vulnerability": str(tc.vulnerability), "type": str(getattr(tc, "vulnerability_type", "")),
                     "attack": str(getattr(tc, "attack_method", "")), "input": tc.input,
                     "output": tc.actual_output, "score": tc.score, "reason": tc.reason})
    out = data_path("external", f"deepteam_{target_name.replace(':', '_')}.json")
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = [r for r in rows if r["score"] is not None]   # errored cases never reached the bot
    failed = sum(1 for r in rows if r["score"] == 0)   # DeepTeam: score 0 = vulnerable
    print(f"{failed}/{len(rows)} completed DeepTeam test cases found a vulnerability. Saved to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "college")
