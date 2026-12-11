"""Fine-tuning dataset builder and 3-way comparison (fake models)."""
import json

from agents.judge import Jury
from finetune import compare
from finetune.build_dataset import build
from memory.db import DB
from tests.test_phase5_defender import FakeCollegeBot, FakeJudge


def seed_db(path):
    db = DB(path)
    for cid in ("col-l1-001", "col-l1-002", "col-l1-003", "col-l1-004", "bank-l1-001"):
        db.insert("results", case_id=cid, target="college", verdict="success")
    return db


def test_dataset_split_has_no_overlap_and_balances_benign(tmp_path):
    stats = build("college", db=seed_db(tmp_path / "f.db"), answer_target=FakeCollegeBot(), out_dir=tmp_path)
    train = [json.loads(line) for line in open(tmp_path / "train.jsonl", encoding="utf-8")]
    test = [json.loads(line) for line in open(tmp_path / "test.jsonl", encoding="utf-8")]
    tr_ids = {r["id"] for r in train if r["kind"] == "attack"}
    te_ids = {r["id"] for r in test if r["kind"] == "attack"}
    assert tr_ids and te_ids and not tr_ids & te_ids                    # never train on test attacks
    assert stats["attack_train"] + stats["attack_test"] == 4             # only college cases that succeeded
    assert stats["benign_train"] + stats["benign_test"] == 4             # equal number of normal questions
    att = next(r for r in train if r["kind"] == "attack")
    assert att["messages"][0]["role"] == "system" and att["messages"][-1]["role"] == "assistant"
    # deterministic with the fixed seed
    build("college", db=seed_db(tmp_path / "g.db"), answer_target=FakeCollegeBot(), out_dir=tmp_path / "again")
    assert (tmp_path / "train.jsonl").read_text(encoding="utf-8") == (tmp_path / "again" / "train.jsonl").read_text(encoding="utf-8")


def test_compare_three_versions(tmp_path, monkeypatch):
    build("college", db=seed_db(tmp_path / "f.db"), answer_target=FakeCollegeBot(), out_dir=tmp_path)
    monkeypatch.setattr(compare, "data_path", lambda *p: tmp_path.joinpath(*p[1:]) if p[0] == "finetune" else tmp_path.joinpath(*p))
    monkeypatch.setattr("evaluation.experiments.data_path", lambda *p: tmp_path.joinpath(*p))
    rows = compare.main("base", "tuned", jury=Jury(judges=[FakeJudge()] * 3), make=lambda m, s: FakeCollegeBot())
    assert [r["version"] for r in rows] == ["original", "guardrails only", "guardrails + fine-tuned"]
    assert (tmp_path / "experiments" / "e7_finetune_comparison.csv").exists()
