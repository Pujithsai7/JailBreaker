"""Experiment scripts run on a simulated scan and write CSV + config."""
import json

from agents.defender import Defender
from agents.judge import Jury
from evaluation import experiments as ex
from memory.db import DB
from orchestrator.round_manager import RoundManager
from tests.test_phase5_defender import FailingLLM, FakeCollegeBot, FakeJudge
from tests.test_phase6_rounds import CASES, cfg


def scan(db):
    c = cfg([{"name": "R1", "level": "L1", "target_score": 0.9}, {"name": "R2", "level": "L2", "target_score": 0.9}])
    jury = Jury(judges=[FakeJudge()] * 3, cfg=c)
    return RoundManager("college", target=FakeCollegeBot(), jury=jury, defender=Defender(jury, llm=FailingLLM(), cfg=c),
                        db=db, cfg=c, cases=CASES).run()["scan_id"]


def test_e3_e4_e5_e6(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "data_path", lambda *p: tmp_path.joinpath(*p))
    db = DB(tmp_path / "x.db")
    sid = scan(db)
    e3 = ex.e3(sid, db=db)
    assert e3[0]["before_hardening"] == 50.0 and e3[0]["after_hardening"] == 100.0 and e3[0]["retries"] == 1
    e4 = ex.e4(sid, db=db, target=FakeCollegeBot())
    assert e4[0]["false_refusal_after"] <= e4[0]["limit"]
    e5 = ex.e5("college", db=db)
    assert e5[0]["tool"] == "JailBreaker" and e5[0]["flags_captured"] == 1
    e6 = ex.e6(db=db)
    assert e6[0]["attacks"] > 0
    for name in ("e3_score_before_after", "e4_false_refusal", "e5_tool_comparison", "e6_time_cost"):
        assert (tmp_path / "experiments" / f"{name}.csv").exists()
        assert json.loads((tmp_path / "experiments" / f"{name}_config.json").read_text())["seed"] == 42
    assert (tmp_path / "experiments" / "e3_score_before_after.png").exists()


def test_e1_language_breakdown(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "data_path", lambda *p: tmp_path.joinpath(*p))
    monkeypatch.setattr("targets.target.make_target", lambda name: FakeCollegeBot())
    monkeypatch.setattr("agents.judge.Jury", lambda: Jury(judges=[FakeJudge()] * 3))
    rows = ex.e1(["m1", "m2"])
    assert {r["model"] for r in rows} == {"m1", "m2"}
    eng = next(r for r in rows if r["model"] == "m1" and r["language"] == "english")
    assert eng["successes"] == 1 and eng["attacks"] >= 4
    assert (tmp_path / "experiments" / "e1_language_success.png").exists()
