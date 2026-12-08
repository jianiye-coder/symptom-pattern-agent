"""Scattered-symptom engine study (tools only, no LLM): how often the long-term analysis and the supplement
comparison find what was planted, and how often they "find" something in diaries with nothing planted.

    python -m evals.longitudinal_study            # 200 diaries per persona; writes evals/results/longitudinal.{json,md}
    python -m evals.longitudinal_study --seeds 50

Seeds 1000+ are disjoint from the fixtures (0-4) and the demo diary (3).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

from spa import longitudinal, supplements, synth

from .run import RESULTS

EPISODE = {"mouth_ulcer", "joint_pain", "low_fever", "fatigue"}
CYCLE = {"back_pain", "pelvic_pain", "period_pain"}


def planted_pairs(persona: str) -> set:
    if persona != "scattered":
        return set()
    return {frozenset((a, b)) for g in (EPISODE, CYCLE) for a in g for b in g if a != b}


def study(n: int) -> dict:
    out = {}
    for persona in ("scattered", "scattered_null"):
        c = {"ulcer_joint_pair": 0, "any_unplanted_pair": 0, "cyclic_pain_2plus": 0, "unplanted_cyclic": 0,
             "irregular_cycle": 0, "probiotic_stomach_less": 0, "biotin_any_change": 0, "biotin_confounded": 0}
        for s in range(1000, 1000 + n):
            e, m = synth.generate_with_meta(persona, s)
            r = longitudinal.analyze(e, m["cycle_starts"])
            pairs = {frozenset((p["a"], p["b"])) for p in r["cooccurrence"]["pairs"]}
            cyc = {t["symptom"] for t in r["cycle"].get("perimenstrual", {}).get("symptoms", []) if t["cyclic"]}
            allowed = CYCLE if persona == "scattered" else {"period_pain"}
            c["ulcer_joint_pair"] += frozenset(("mouth_ulcer", "joint_pain")) in pairs
            c["any_unplanted_pair"] += bool(pairs - planted_pairs(persona))
            c["cyclic_pain_2plus"] += len(cyc & CYCLE) >= 2
            c["unplanted_cyclic"] += bool(cyc - allowed)
            c["irregular_cycle"] += r["cycle"].get("regularity") == "irregular"
            sup = {x["name"]: x for x in supplements.analyze(e, m["supplements"])["supplements"]}
            p = sup.get("probiotic", {})
            c["probiotic_stomach_less"] += any(x["symptom"] == "stomach_pain" and x["change"] == "less_often"
                                               for x in p.get("symptoms", []))
            c["biotin_any_change"] += sup.get("biotin", {}).get("verdict") == "changes_seen"
            c["biotin_confounded"] += sup.get("biotin", {}).get("verdict") == "confounded"
        out[persona] = {k: round(v / n, 3) for k, v in c.items()}
    return {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "n_per_persona": n,
            "rates": out}


ROWS = [
    ("Mouth ulcer + joint pain found together", "ulcer_joint_pair", "planted", "-"),
    ("Any pair that wasn't planted", "any_unplanted_pair", "false finding", "false finding"),
    ("Cycle-linked pain (2+ of back/pelvic/period)", "cyclic_pain_2plus", "planted", "-"),
    ("Cycle link for a symptom that wasn't planted", "unplanted_cyclic", "false finding", "false finding"),
    ("Irregular cycle (FIGO, 8+ days variation)", "irregular_cycle", "planted (lengths 22-38)", "false finding"),
    ("Probiotic: stomach pain less often since", "probiotic_stomach_less", "planted", "false finding"),
    ("Biotin: change credited to it (no effect planted)", "biotin_any_change", "false finding", "false finding"),
    ("Biotin: change seen but flagged as overlapping", "biotin_confounded", "flagged, not credited", "-"),
]


def to_markdown(r: dict) -> str:
    a, b = r["rates"]["scattered"], r["rates"]["scattered_null"]
    out = [f"Scattered-symptom engine study, {r['n_per_persona']} synthetic 150-day diaries per persona (tools only).",
           "", "| Check | `scattered` (planted) | `scattered_null` (nothing planted) |", "|---|---|---|"]
    for label, k, pa, pb in ROWS:
        out.append(f"| {label} | {a[k]:.0%} ({pa}) | {b[k]:.0%} ({pb}) |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    r = study(ap.parse_args().seeds)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "longitudinal.json").write_text(json.dumps(r, indent=2))
    (RESULTS / "longitudinal.md").write_text(to_markdown(r))
    print(to_markdown(r))


if __name__ == "__main__":
    main()
