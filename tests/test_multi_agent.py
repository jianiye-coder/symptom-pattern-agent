"""Multi-agent system: shared memory, scattered-symptom analysis, supplements, research citations, routing."""
import datetime as dt
import json

import pytest

from spa import longitudinal, research, supplements, synth
from spa.agents.base import Workspace
from spa.agents.orchestrator import Orchestrator, route
from spa.extraction import rule_extract
from spa.llm import MockLLM
from spa.memory import MemoryStore

TODAY = dt.date(2026, 12, 7)


def _setup(persona="scattered", seed=3):
    st = MemoryStore()
    o = Orchestrator(st, MockLLM())
    entries, meta = synth.generate_ending(persona, seed, TODAY)
    st.add_entries("u", entries)
    for s in meta["cycle_starts"]:
        st.add_cycle_start("u", s)
    st.update_profile("u", {"supplements": meta.get("supplements", []), "track_cycle": True})
    return st, o


# ---------------------------------------------------------------- extraction
def test_chinese_and_unscored_symptoms_supplements_period():
    e = rule_extract("今天腰酸背痛，舌头长泡，胃疼6分，没有头痛。睡了五个半小时。吃了益生菌和生物素。例假来了")
    assert e.symptoms == {"back_pain": 4, "mouth_ulcer": 4, "stomach_pain": 6, "headache": 0}
    assert e.sleep_hours == 5.5 and set(e.meds) == {"probiotic", "biotin"} and e.period_started
    assert set(e.unrated) == {"back_pain", "mouth_ulcer"}
    en = rule_extract("back ache and a tongue blister, slept 6 hours, took probiotics")
    assert en.symptoms == {"back_pain": 4, "mouth_ulcer": 4} and en.meds == ["probiotic"]
    assert rule_extract("nothing unusual today").nothing_unusual
    assert rule_extract("cheilitis 6", ("cheilitis",)).symptoms == {"cheilitis": 6}


# ---------------------------------------------------------------- longitudinal
def test_longitudinal_finds_planted_structure_and_not_null():
    e, m = synth.generate_with_meta("scattered", 3)
    r = longitudinal.analyze(e, m["cycle_starts"])
    pairs = {frozenset((p["a"], p["b"])) for p in r["cooccurrence"]["pairs"]}
    assert frozenset(("mouth_ulcer", "joint_pain")) in pairs
    cyclic = {t["symptom"] for t in r["cycle"]["perimenstrual"]["symptoms"] if t["cyclic"]}
    assert {"back_pain", "pelvic_pain", "period_pain"} <= cyclic
    assert r["cycle"]["regularity"] == "irregular"
    assert {"cyclic_pain", "irregular_cycle", "ulcers_plus"} <= {a["key"] for a in r["attention"]}
    false = 0
    for s in range(20):
        e, m = synth.generate_with_meta("scattered_null", 300 + s)
        r = longitudinal.analyze(e, m["cycle_starts"])
        false += bool(r["cooccurrence"]["pairs"])
        assert r["cycle"]["regularity"] == "regular"
        assert not [t for t in r["cycle"]["perimenstrual"]["symptoms"] if t["cyclic"] and t["symptom"] != "period_pain"]
    assert false <= 2


def test_attention_items_are_questions_not_diagnoses():
    e, m = synth.generate_with_meta("scattered", 3)
    for a in longitudinal.analyze(e, m["cycle_starts"])["attention"]:
        assert a["question"].endswith("?")
        assert "you have" not in a["text"].lower() and "diagnos" not in a["text"].lower()


def test_missing_days_are_unknown_not_quiet():
    e, m = synth.generate_with_meta("scattered", 3)
    r = longitudinal.analyze(e, m["cycle_starts"])
    assert r["logged_days"] == len(e) < r["span_days"]


# ---------------------------------------------------------------- supplements
def test_supplement_effect_detected_and_overlap_reported():
    e, m = synth.generate_with_meta("scattered", 3)
    res = {x["name"]: x for x in supplements.analyze(e, m["supplements"])["supplements"]}
    assert res["probiotic"]["verdict"] == "changes_seen"
    assert any(s["symptom"] == "stomach_pain" and s["change"] == "less_often" for s in res["probiotic"]["symptoms"])
    b = res["biotin"]  # its "since" window ends the day before the probiotic started (or the overlap is named)
    assert b["verdict"] == "no_clear_change" and (b["compared_until"] or "probiotic" in b["overlaps_with"])
    assert "blood test" in res["biotin"]["note"]


def test_supplement_without_baseline_says_so_and_never_advises():
    e, _ = synth.generate_with_meta("scattered", 3)
    r = supplements.effect(e, "zinc", e[3].date.isoformat())
    assert r["status"] == "no_baseline" and "stop" not in r["summary"].lower().replace("stopp", "")


# ---------------------------------------------------------------- research
def test_citation_check_removes_ids_not_retrieved():
    text, bad = research.check_citations("A [PMID:111] B [PMID:999] C [S2:abc]", {"PMID:111"})
    assert bad == ["PMID:999", "S2:abc"] and "[PMID:111]" in text and "999" not in text


def test_offline_research_uses_cached_real_papers():
    r = research.search_topic("condition:endometriosis", mode="offline")
    assert r["origin"] == "cache" and r["papers"]
    assert all(p["cite"].startswith("PMID:") and p["url"].startswith("https://pubmed") for p in r["papers"])
    assert research.search_topic("not-a-topic", mode="offline")["status"] == "no_topic"


# ---------------------------------------------------------------- routing and pipeline
@pytest.mark.parametrize("msg,expected", [
    ("今天腰酸背痛，舌头长泡", "log"), ("back ache, slept 6 hours", "log"),
    ("Why do I keep getting mouth ulcers?", "why"), ("What does research say about my pain?", "research"),
    ("make me a plan", "plan"), ("is it working?", "review"), ("What should I tell my doctor?", "report"),
    ("Should I stop taking biotin?", "qa"), ("did magnesium help?", "qa"),
])
def test_routing(msg, expected):
    assert route(msg) == expected


def test_checkup_writes_shared_memory_with_agent_attribution():
    st, o = _setup()
    r = o.checkup("u", TODAY)
    assert [x["agent"] for x in r["outputs"]] == ["pattern", "longitudinal", "research", "root_cause", "protocol",
                                                  "preventive"]
    hyps = st.hypotheses("u")
    assert any(h["kind"] == "discuss" and h["key"] == "discuss:cyclic_pain" for h in hyps)
    assert all(h["created_by"] == "root_cause" for h in hyps)
    assert st.evidence("u") and all(p["created_by"] == "research" for p in st.evidence("u"))
    visit = next(i for i in st.interventions("u") if i["key"] == "clinician:visit")
    assert any("cycle" in q for q in visit["questions"])
    agents = {l["agent"] for l in st.agent_log("u")}
    assert {"pattern", "longitudinal", "research", "root_cause", "protocol", "preventive", "orchestrator"} <= agents
    # every citation in the research text was actually stored
    cites = set(research.CITE_RE.findall(r["outputs"][2]["text"]))
    stored = {(p["cite"].split(":")[0], p["cite"].split(":")[1]) for p in st.evidence("u")}
    assert cites and cites <= stored


def test_user_status_survives_rerun():
    st, o = _setup()
    o.checkup("u", TODAY)
    h = next(h for h in st.hypotheses("u") if h["key"] == "discuss:irregular_cycle")
    st.set_hypothesis_status("u", h["id"], "ruled_out")
    o.checkup("u", TODAY)
    assert next(x for x in st.hypotheses("u") if x["key"] == "discuss:irregular_cycle")["status"] == "ruled_out"


def test_why_question_focuses_on_the_symptom():
    st, o = _setup()
    r = o.handle("u", "Why do I keep getting mouth ulcers?", today=TODAY)
    first = r["outputs"][0]
    assert first["agent"] == "longitudinal" and "mouth ulcer" in first["text"].lower()
    assert "joint pain" in first["text"].lower()


def test_intake_followups_and_answers_update_entry():
    st = MemoryStore()
    o = Orchestrator(st, MockLLM())
    st.add_entries("u", synth.generate_ending("pem", 1, TODAY - dt.timedelta(days=1))[0])
    ws = Workspace(st, "u", MockLLM(), TODAY)
    out = o.intake.log(ws, "stomach ache and a tongue blister, really stressed, took zinc", TODAY)
    fields = [q["field"] for q in out.data["questions"]]
    assert "sleep_hours" in fields or "new_med:zinc" in fields
    qs = {q["field"]: q for q in st.questions("u")}
    if "sleep_hours" in qs:
        o.intake.answer(ws, qs["sleep_hours"]["id"], "about 6.5 hours")
        assert st.get_entries("u", TODAY.isoformat(), TODAY.isoformat())[0].sleep_hours == 6.5
    assert out.data["symptoms"] == {"stomach_pain": 4, "mouth_ulcer": 4}
    assert "zinc (med/supplement)" in out.data["possible_triggers"]


def test_red_flag_message_gets_care_notice_first():
    st, o = _setup()
    r = o.handle("u", "chest pain and I fainted this morning", today=TODAY)
    assert r["outputs"][0]["agent"] in ("safety", "pattern")
    assert "seek medical care" in r["outputs"][0]["text"].lower()


def test_export_contains_every_shared_table():
    st, o = _setup()
    o.checkup("u", TODAY)
    ex = st.export_user("u")
    for k in ("entries", "facts", "hypotheses", "interventions", "evidence", "agent_log", "cycle_starts", "profile"):
        assert k in ex
    json.dumps(ex, default=str)
