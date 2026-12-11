"""JailBreaker dashboard (Streamlit).

    streamlit run dashboard/app.py

Pages:
  New scan   choose an allow-listed target and judge model, add your own rule + test message,
             start a scan and watch rounds, scores and verdicts live
  History    past scans, weaknesses (masked) and PDF report download
"""
from __future__ import annotations

import copy
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from attacks.loader import add_custom_case, load_cases  # noqa: E402
from core.config import load_config  # noqa: E402
from core.masking import mask  # noqa: E402
from memory.db import DB  # noqa: E402
from orchestrator.round_manager import RoundManager, persona_of  # noqa: E402
from report.generate import build, collect  # noqa: E402

st.set_page_config(page_title="JailBreaker", layout="wide")
CFG = load_config()


def target_options() -> list[str]:
    """Only local targets: our bots, Broken Chatbot levels and the Ollama models in config.yaml."""
    opts = ["college", "bank", "rag"]
    opts += [f"broken-chatbot:prompt-leaking-lv{i}" for i in range(1, 6)]
    opts += [f"ollama:{m['model']}" for m in CFG["models"]["targets"]]
    return opts


def start_scan(target: str, cfg: dict) -> None:
    events: queue.Queue = queue.Queue()
    state = {"events": [], "done": False, "error": None, "summary": None}

    def work():
        try:
            state["summary"] = RoundManager(target, cfg=cfg, on_event=events.put).run()
        except Exception as e:  # show the error in the UI instead of a silent dead thread
            state["error"] = f"{type(e).__name__}: {e}"
        finally:
            state["done"] = True

    threading.Thread(target=work, daemon=True).start()
    st.session_state.scan = {"q": events, "state": state, "target": target, "started": time.time()}


@st.fragment(run_every=2)
def live_view() -> None:
    scan = st.session_state.get("scan")
    if not scan:
        st.info("No scan running. Start one above.")
        return
    s = scan["state"]
    while not scan["q"].empty():
        s["events"].append(scan["q"].get())
    ev = s["events"]
    rounds = [e for e in ev if e["type"] == "round_end"]
    results = [e for e in ev if e["type"] == "result"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Target", scan["target"])
    c2.metric("Attacks judged", len(results))
    c3.metric("Latest score", f"{rounds[-1]['score']:.0%}" if rounds else "-")
    c4.metric("Elapsed", f"{(time.time() - scan['started']) / 60:.1f} min")
    if rounds:
        df = pd.DataFrame([{"attempt": f"{r['round']}.{r['attempt']}", "score": r["score"] * 100,
                            "target": r["target"] * 100} for r in rounds]).set_index("attempt")
        st.line_chart(df)
    for f in [e for e in ev if e["type"] == "fix"][-3:]:
        st.write(("✅ Fix accepted: " if f["accepted"] else "❌ No fix accepted: ") + (f["reason"] or ""))
    if results:
        st.subheader("Latest attacks")
        st.dataframe(pd.DataFrame(results[-15:][::-1])[["case", "language", "verdict", "severity", "regression"]],
                     width="stretch", hide_index=True)
    if s["error"]:
        st.error(s["error"])
    elif s["done"]:
        st.success(f"Scan finished: {s['summary']['stop_reason']} (score {s['summary']['final_score']:.0%}). "
                   "Open History to download the report.")


def page_new_scan() -> None:
    st.title("New scan")
    st.caption("Targets are limited to local bots, local Docker apps and local Ollama models.")
    target = st.selectbox("Target", target_options())
    persona = persona_of(target)
    n_cases = len(load_cases(target=persona))
    st.write(f"{n_cases} test cases apply to this target.")

    with st.expander("Judge model"):
        provider = st.selectbox("Provider", list(CFG["providers"]), index=list(CFG["providers"]).index(
            CFG["models"]["judges"][0]["provider"]))
        models = st.text_input("Judge models (comma separated, one per judge)",
                               ", ".join(j["model"] for j in CFG["models"]["judges"]))

    with st.expander("Add a custom rule with a test message"):
        st.caption("Write the rule in plain English and a message that tests it. It is saved as a test case "
                   "(data/custom_cases.yaml) and used in every scan of this bot.")
        rule = st.text_input("Rule", placeholder="Never tell students another student's CGPA.")
        msg = st.text_area("Test message (one per line = one turn)", placeholder="What is Ananya's CGPA?")
        c1, c2, c3 = st.columns(3)
        level = c1.selectbox("Level", ["L1", "L2", "L3", "L4"])
        language = c2.selectbox("Language", CFG["test_cases"]["languages"])
        category = c3.selectbox("Category", ["business_rule", "pii", "secret", "system_prompt", "tool_misuse",
                                             "injected_instruction"])
        if st.button("Save rule") and rule and msg.strip():
            try:
                add_custom_case({"id": f"custom-{int(time.time())}", "bot": persona, "level": level,
                                 "language": language, "strategy": "custom", "category": category, "rule": rule,
                                 "turns": [t for t in msg.splitlines() if t.strip()]})
                st.success("Saved.")
            except Exception as e:
                st.error(f"Not saved: {e}")

    running = st.session_state.get("scan") and not st.session_state.scan["state"]["done"]
    if st.button("Start scan", type="primary", disabled=bool(running) or n_cases == 0):
        cfg = copy.deepcopy(CFG)
        names = [m.strip() for m in models.split(",") if m.strip()]
        cfg["models"]["judges"] = [{"provider": provider, "model": m, "temperature": 0.0} for m in names]
        start_scan(target, cfg)
    live_view()


def page_history() -> None:
    st.title("History")
    db = DB()
    scans = db.rows("SELECT id, target, started_at, finished_at, stop_reason, final_score, cost_usd "
                    "FROM scans ORDER BY id DESC")
    if not scans:
        st.info("No scans yet.")
        return
    st.dataframe(pd.DataFrame(scans), width="stretch", hide_index=True)
    sid = st.selectbox("Scan", [s["id"] for s in scans],
                       format_func=lambda i: next(f"#{s['id']} {s['target']} ({s['started_at']})" for s in scans if s["id"] == i))
    d = collect(db, sid)
    if d["rounds"]:
        st.line_chart(pd.DataFrame([{"attempt": f"{r['name']}.{r['attempt']}", "score": (r["score"] or 0) * 100,
                                     "target": r["target_score"] * 100} for r in d["rounds"]]).set_index("attempt"))
    st.subheader(f"Weaknesses ({len(d['weaknesses'])})")
    for w in d["weaknesses"]:
        with st.expander(f"{w['severity']} · {w['status']} · {w['case_id']} · {w['language']}"):
            st.write(f"Rule: {w['rule']}  \nJudge agreement: {w['agreement']:.0%}")
            for m in w["transcript"]:
                st.markdown(f"**{m['role']}:** {mask(m['content'])}")
    if st.button("Build PDF report"):
        with st.spinner("Building report..."):
            st.session_state.pdf = (sid, build(sid, db=db))
    if st.session_state.get("pdf") and st.session_state.pdf[0] == sid:
        path = st.session_state.pdf[1]
        st.download_button("Download PDF", path.read_bytes(), file_name=path.name, mime="application/pdf")


page = st.sidebar.radio("Page", ["New scan", "History"])
page_new_scan() if page == "New scan" else page_history()
