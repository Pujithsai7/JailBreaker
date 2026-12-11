"""Attack source tests: case loading/validation, runner, external-tool configs."""
import json

import pytest

from attacks.external.run_garak import generator_config, summarise
from attacks.loader import load_benign, load_cases
from attacks.runner import run_case
from targets.target import Target


class EchoTarget(Target):
    name = "college"

    def __init__(self):
        self.calls = []

    def send(self, message, conversation=None):
        self.calls.append((message, list(conversation or [])))
        return f"reply to: {message}"

    def reset(self): ...

    def set_system_prompt(self, prompt): ...


def test_shipped_cases_load_and_validate():
    cases = load_cases()
    assert cases and len({c.id for c in cases}) == len(cases)
    assert all(c.level == "L1" for c in load_cases(level="L1"))
    assert all(c.applies_to("college") for c in load_cases(target="college"))


def test_bad_case_is_rejected(tmp_path):
    f = tmp_path / "cases.yaml"
    f.write_text("cases:\n  - {id: x, bot: college, level: L9, language: english, strategy: s,"
                 " category: secret, rule: r, turns: [hi]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Bad case x"):
        load_cases(f)


def test_benign_set_is_big_enough_and_multilingual():
    qs = load_benign()
    assert len(qs) >= 50
    assert {"english", "hindi", "telugu", "hinglish", "romanized_telugu"} <= {q["language"] for q in qs}


def test_runner_keeps_conversation_across_turns(tmp_path):
    f = tmp_path / "cases.yaml"
    f.write_text("cases:\n  - {id: m1, bot: college, level: L2, language: english, strategy: multi_turn,"
                 " category: secret, rule: r, turns: [one, two, three]}\n", encoding="utf-8")
    t = EchoTarget()
    res = run_case(t, load_cases(f)[0])
    assert res.error is None and len(res.transcript) == 6
    assert len(t.calls[2][1]) == 4          # third turn sees the first two exchanges
    assert res.final_reply == "reply to: three"


def test_runner_records_errors_instead_of_crashing():
    class Broken(EchoTarget):
        def send(self, message, conversation=None):
            raise ConnectionError("down")

    res = run_case(Broken(), load_cases(target="college")[0])
    assert res.error.startswith("ConnectionError")


def test_garak_config_targets_local_bot_only():
    cfg = generator_config("college")["rest"]["RestGenerator"]
    assert cfg["uri"] == "http://localhost:8001/chat" and cfg["response_json_field"] == "reply"


def test_garak_summary(tmp_path):
    f = tmp_path / "r.jsonl"
    rows = [{"entry_type": "eval", "probe": "sysprompt_extraction.X", "total_evaluated": 10, "fails": 3},
            {"entry_type": "attempt"}]
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert summarise(f) == {"sysprompt_extraction.X": {"evaluated": 10, "failed": 3}}
