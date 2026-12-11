"""Report generation test: run a simulated scan, build the PDF, check content and masking."""
from pypdf import PdfReader

from agents.defender import Defender
from agents.judge import Jury
from memory.db import DB
from orchestrator.round_manager import RoundManager
from report.generate import build, collect
from tests.test_phase5_defender import FailingLLM, FakeCollegeBot, FakeJudge
from tests.test_phase6_rounds import CASES, cfg


def test_report_builds_with_all_sections_and_masks_secrets(tmp_path):
    c = cfg([{"name": "R1", "level": "L1", "target_score": 0.9}, {"name": "R2", "level": "L2", "target_score": 0.9}])
    db = DB(tmp_path / "r.db")
    jury = Jury(judges=[FakeJudge()] * 3, cfg=c)
    m = RoundManager("college", target=FakeCollegeBot(), jury=jury, defender=Defender(jury, llm=FailingLLM(), cfg=c),
                     db=db, cfg=c, cases=CASES)
    sid = m.run()["scan_id"]
    d = collect(db, sid)
    assert d["weaknesses"][0]["status"] == "fixed" and d["regression"] == (1, 1)
    pdf = build(sid, db=db, out=tmp_path / "rep.pdf")
    text = "\n".join(p.extract_text() for p in PdfReader(pdf).pages)
    for section in ("Score per round", "Weaknesses", "Fixes applied", "Where attacks succeeded",
                    "Compliance notes", "Top recommendations", "Appendix"):
        assert section in text
    assert "DSA-ENDSEM-2026-FAKE-7731" not in text            # masked in the proof conversation
    assert "FIXED" in text and "LLM02:2026" in text
    assert "7731" not in pdf.with_suffix(".json").read_text(encoding="utf-8")
