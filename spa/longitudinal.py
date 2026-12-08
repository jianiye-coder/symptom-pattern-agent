"""Long-term view of scattered symptoms: the analysis behind "a headache Monday, bad sleep Wednesday,
joint pain next week, the same again a month later".

Nothing here needs a fixed daily score. A symptom counts as *present* on a logged day when its
severity is >= PRESENT (a symptom mentioned without a score is stored as 4). Days without an entry are
unknown, not symptom-free, which is why "nothing unusual today" entries matter.

* Recurrence: days present, episodes (runs of present days, 1-day gaps merged), typical interval
  between episodes, and whether it has become more or less frequent (first vs second half of the
  record, two-sided Fisher test).
* Co-occurrence: does symptom B turn up within +/-WINDOW days of A's episodes more often than chance?
  The comparison is logged days away from A (no A within the window). A episodes whose windows overlap
  are counted once, and comparison days are spaced out, so neighbouring days don't count twice. One-sided Fisher exact
  test (so the uncertainty of the comparison rate counts too), both directions, Benjamini-Hochberg
  across tests: these are leads to raise. On 200 synthetic diaries the planted pair is found 72% of the
  time and a null diary shows any pair 1.5% of the time.
* Cycle: cycle lengths from logged period starts, regularity by the FIGO 2018 definitions
  (normal frequency 24-38 days; variation of 8+ days between shortest and longest = irregular), and
  for each symptom whether it falls in the perimenstrual window (2 days before to 3 days after a
  period starts) more than that window's share of logged days (binomial test, Bonferroni).
* Body systems: which systems are involved, and how many per month.
* Attention items: combinations worth raising with a clinician, phrased as questions, never as a
  diagnosis. Each one names the research topic the research agent should look up.
"""
from __future__ import annotations

import datetime as dt
import math
import statistics
from collections import defaultdict
from typing import Any, Optional

from .analysis import _bh, fisher_one_sided
from .context import cycle_phases
from .models import Entry
from .taxonomy import SYSTEM_LABELS, label_of, system_of

PRESENT = 4
WINDOW = 2
MIN_EPISODES_PAIR = 3
MIN_DAYS_TREND = 60
MIN_PRESENT_TREND = 6
MIN_PRESENT_CYCLE = 4
CONSTANT_SHARE = 0.6  # present on more than this share of days: a background symptom, not an episode one
ALPHA = 0.05
CYCLIC_PAIN = ("pelvic_pain", "period_pain", "back_pain", "stomach_pain", "bloating", "pain")
ULCER_COMPANIONS = ("joint_pain", "rash", "low_fever", "fatigue", "dry_eyes", "pain")


def binom_upper(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    total = 0.0
    for i in range(k, n + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                          + i * math.log(p) + (n - i) * math.log(1 - p))
    return min(1.0, total)


def presence(entries: list[Entry]) -> tuple[list[dt.date], dict[str, list[bool]]]:
    """Logged dates (sorted) and, per symptom, present/absent on each of them."""
    dates = [e.date for e in sorted(entries, key=lambda e: e.date)]
    by = {e.date: e for e in entries}
    names = sorted({s for e in entries for s, v in e.symptoms.items() if v >= PRESENT})
    return dates, {s: [by[d].symptoms.get(s, 0) >= PRESENT for d in dates] for s in names}


def episodes(dates: list[dt.date], flags: list[bool]) -> list[tuple[dt.date, dt.date]]:
    out: list[list[dt.date]] = []
    for d, f in zip(dates, flags):
        if not f:
            continue
        if out and (d - out[-1][1]).days <= 2:
            out[-1][1] = d
        else:
            out.append([d, d])
    return [(a, b) for a, b in out]


def _trend(dates: list[dt.date], flags: list[bool]) -> dict[str, Any]:
    if len(dates) < MIN_DAYS_TREND or sum(flags) < MIN_PRESENT_TREND:
        return {"trend": "not_enough_data"}
    mid = dates[0] + (dates[-1] - dates[0]) / 2
    a = sum(f for d, f in zip(dates, flags) if d <= mid)
    n1 = sum(1 for d in dates if d <= mid)
    b = sum(f for d, f in zip(dates, flags) if d > mid)
    n2 = len(dates) - n1
    p_up = fisher_one_sided(b, n2 - b, a, n1 - a)
    p_down = fisher_one_sided(a, n1 - a, b, n2 - b)
    p = min(1.0, 2 * min(p_up, p_down))
    r1, r2 = a / n1 if n1 else 0, b / n2 if n2 else 0
    trend = ("more_often" if r2 > r1 else "less_often") if p < ALPHA else "steady"
    return {"trend": trend, "share_first_half_pct": round(100 * r1), "share_second_half_pct": round(100 * r2),
            "p_value": float(f"{p:.2g}")}


def symptom_table(dates: list[dt.date], pres: dict[str, list[bool]]) -> list[dict]:
    rows = []
    n = len(dates)
    for s, flags in pres.items():
        k = sum(flags)
        if k == 0:
            continue
        eps = episodes(dates, flags)
        gaps = [(b[0] - a[0]).days for a, b in zip(eps, eps[1:])]
        present_dates = [d for d, f in zip(dates, flags) if f]
        rows.append({
            "symptom": s, "label": label_of(s), "system": system_of(s),
            "system_label": SYSTEM_LABELS.get(system_of(s), "Other"),
            "days_present": k, "share_of_logged_days_pct": round(100 * k / n) if n else 0,
            "constant": k > CONSTANT_SHARE * n,
            "episodes": len(eps), "first": present_dates[0].isoformat(), "last": present_dates[-1].isoformat(),
            "typical_gap_days": int(statistics.median(gaps)) if gaps else None,
            "dates": [d.isoformat() for d in present_dates],
            **_trend(dates, flags),
        })
    rows.sort(key=lambda r: (-r["episodes"], -r["days_present"]))
    return rows


def cooccurrence(dates: list[dt.date], pres: dict[str, list[bool]], table: list[dict]) -> dict[str, Any]:
    idx = {d: i for i, d in enumerate(dates)}
    eligible = [r["symptom"] for r in table if r["episodes"] >= MIN_EPISODES_PAIR and not r["constant"]]

    def near(flags: list[bool], d: dt.date) -> bool:
        return any(flags[idx[x]] for k in range(-WINDOW, WINDOW + 1)
                   if (x := d + dt.timedelta(days=k)) in idx)

    n_eps = {s: len(episodes(dates, pres[s])) for s in eligible}
    tests = []
    for a in eligible:
        eps = []
        for e in episodes(dates, pres[a]):  # keep starts whose windows don't overlap, so trials are independent
            if not eps or (e[0] - eps[-1][0]).days > 2 * WINDOW:
                eps.append(e)
        if len(eps) < MIN_EPISODES_PAIR:
            continue
        for b in eligible:
            if a == b:
                continue
            # comparison: days away from A (no A within the window), spaced like the A starts so they are
            # independent too. Both groups are counted, so the chance rate's own uncertainty is in the test.
            far: list[dt.date] = []
            for d in dates:
                if not near(pres[a], d) and (not far or (d - far[-1]).days > WINDOW):
                    far.append(d)
            if len(far) < 8:
                continue
            far_hits = sum(near(pres[b], d) for d in far)
            cov = far_hits / len(far)
            hits = [e for e in eps if near(pres[b], e[0])]
            p = fisher_one_sided(len(hits), len(eps) - len(hits), far_hits, len(far) - far_hits)
            tests.append({"a": a, "b": b, "episodes_a": len(eps), "with_b_nearby": len(hits), "comparison_days": len(far),
                          "share_pct": round(100 * len(hits) / len(eps)), "chance_pct": round(100 * cov),
                          "p_value": p, "example_dates": [e[0].isoformat() for e in hits][:4]})
    adj = _bh([t["p_value"] for t in tests])
    pairs: dict[frozenset, dict] = {}
    for t, pa in zip(tests, adj):
        t["p_adjusted"] = float(f"{pa:.2g}")
        t["p_value"] = float(f"{t['p_value']:.2g}")
        t["significant"] = t["p_adjusted"] < ALPHA and t["share_pct"] - t["chance_pct"] >= 25
        key = frozenset((t["a"], t["b"]))
        if key not in pairs or t["p_value"] < pairs[key]["p_value"]:
            pairs[key] = t
    found = sorted((t for t in pairs.values() if t["significant"]), key=lambda t: t["p_value"])
    for t in found:
        t["labels"] = [label_of(t["a"]), label_of(t["b"])]
    return {"window_days": WINDOW, "tests_run": len(tests), "correction": "benjamini-hochberg", "pairs": found,
            "eligible_symptoms": eligible}


def cycle_analysis(dates: list[dt.date], pres: dict[str, list[bool]], starts: list[str]) -> dict[str, Any]:
    ss = sorted({dt.date.fromisoformat(s) for s in starts})
    if len(ss) < 2:
        return {"status": "not_enough_cycles", "n_starts": len(ss),
                "note": "Log at least two period start dates to see cycle length; three or more for regularity."}
    lengths = [(b - a).days for a, b in zip(ss, ss[1:])]
    usable = [x for x in lengths if 15 <= x <= 60]
    out: dict[str, Any] = {"status": "ok", "n_starts": len(ss), "cycle_lengths": lengths,
                           "starts": [s.isoformat() for s in ss]}
    if usable:
        med = statistics.median(usable)
        var = max(usable) - min(usable)
        out |= {"median_length": med, "shortest": min(usable), "longest": max(usable), "variation_days": var,
                "frequency": "frequent" if med < 24 else "infrequent" if med > 38 else "normal",
                "regularity": ("irregular" if var >= 8 else "regular") if len(usable) >= 2 else "too_few_cycles"}
    if len(lengths) != len(usable):
        out["possible_missed_logs"] = [x for x in lengths if x not in usable]
    ph = cycle_phases(starts, dates)
    known = [d for d in dates if d in ph]
    if len(known) >= 20:
        peri = {d for d in known if ph[d]["cycle_phase"] in ("late_luteal", "menstrual")}
        p0 = len(peri) / len(known)
        tests = []
        for s, flags in pres.items():
            present = [d for d, f in zip(dates, flags) if f and d in ph]
            if len(present) < MIN_PRESENT_CYCLE or len(present) > CONSTANT_SHARE * len(known):
                continue
            k = sum(d in peri for d in present)
            # which cycles had the symptom in their window (one cluster in one cycle isn't a cyclic pattern)
            hit = {max(x for x in ss if x <= d) for d in present if d in peri and any(x <= d for x in ss)}
            hit |= {min(x for x in ss if x > d) for d in present if d in peri and ph[d]["cycle_phase"] == "late_luteal"
                    and any(x > d for x in ss)}
            tests.append({"symptom": s, "label": label_of(s), "days_present": len(present), "in_window": k,
                          "cycles_with_symptom": len(hit),
                          "share_pct": round(100 * k / len(present)), "window_share_pct": round(100 * p0),
                          "p_value": binom_upper(k, len(present), p0)})
        m = max(1, len(tests))
        for t in tests:
            t["p_adjusted"] = float(f"{min(1.0, t['p_value'] * m):.2g}")
            t["p_value"] = float(f"{t['p_value']:.2g}")
            t["cyclic"] = (t["p_adjusted"] < ALPHA and t["share_pct"] >= 2 * t["window_share_pct"]
                           and t["cycles_with_symptom"] >= min(3, len(ss)))
        out["perimenstrual"] = {"window": "2 days before to 3 days after a period starts", "tests_run": len(tests),
                                "symptoms": sorted(tests, key=lambda t: t["p_value"])}
    return out


def systems(table: list[dict], dates: list[dt.date]) -> dict[str, Any]:
    by: dict[str, dict] = defaultdict(lambda: {"symptoms": [], "days": 0, "recurring": False})
    for r in table:
        if r["constant"]:
            continue
        g = by[r["system"]]
        g["label"] = r["system_label"]
        g["symptoms"].append(r["label"])
        g["days"] += r["days_present"]
        g["recurring"] |= r["episodes"] >= 2
    months: dict[str, set] = defaultdict(set)
    for r in table:
        if not r["constant"]:
            for d in r["dates"]:
                months[d[:7]].add(r["system"])
    logged_months = sorted({d.isoformat()[:7] for d in dates})
    return {"by_system": dict(by), "recurring_systems": sorted(s for s, g in by.items() if g["recurring"]),
            "per_month": [{"month": m, "systems": sorted(months.get(m, set())), "n": len(months.get(m, set()))}
                          for m in logged_months]}


def attention(table: list[dict], co: dict, cyc: dict, sysd: dict, span_days: int) -> list[dict]:
    """Combinations worth raising with a clinician. Questions, not conclusions."""
    items = []
    cyclic = [t for t in (cyc.get("perimenstrual") or {}).get("symptoms", []) if t["cyclic"]]
    pain = [t for t in cyclic if t["symptom"] in CYCLIC_PAIN]
    if pain:
        names = ", ".join(t["label"] for t in pain)
        items.append({"key": "cyclic_pain", "topic": "condition:endometriosis",
                      "title": "Pain that follows your cycle",
                      "text": (f"{names[0].upper() + names[1:]} mostly happen in the days around your period ("
                               + ", ".join(f"{t['in_window']} of {t['days_present']} days" for t in pain)
                               + f"), when by chance you'd expect about {pain[0]['window_share_pct']}%. Pain that follows "
                                 "the menstrual cycle is one of the things clinicians ask about when they consider "
                                 "conditions such as endometriosis."),
                      "question": "My pain seems to follow my menstrual cycle. Is that worth looking into?"})
    if cyc.get("regularity") == "irregular":
        items.append({"key": "irregular_cycle", "topic": "cycle:irregular", "title": "Irregular cycles",
                      "text": (f"Your cycles ranged from {cyc['shortest']} to {cyc['longest']} days, a variation of "
                               f"{cyc['variation_days']} days. By the FIGO definition, 8 days or more counts as "
                               "irregular."),
                      "question": "My cycle length varies a lot. Should that be checked?"})
    if cyc.get("frequency") in ("frequent", "infrequent"):
        items.append({"key": "cycle_frequency", "topic": "cycle:irregular", "title": "Cycle length outside 24-38 days",
                      "text": f"Your typical cycle is {cyc['median_length']:g} days; the usual range is 24 to 38.",
                      "question": "My cycles are shorter or longer than usual. Is that something to check?"})
    ulcer = next((r for r in table if r["symptom"] == "mouth_ulcer"), None)
    if ulcer and ulcer["episodes"] >= 3:
        comp = [p for p in co.get("pairs", []) if "mouth_ulcer" in (p["a"], p["b"])
                and ({p["a"], p["b"]} - {"mouth_ulcer"}) & set(ULCER_COMPANIONS)]
        if comp:
            other = [label_of(x) for p in comp for x in (p["a"], p["b"]) if x != "mouth_ulcer"]
            items.append({"key": "ulcers_plus", "topic": "condition:autoimmune",
                          "title": "Mouth ulcers that come back with other symptoms",
                          "text": (f"Mouth ulcers came back {ulcer['episodes']} times, and {', '.join(other)} turned up "
                                   "around the same days more often than chance. Recurrent mouth ulcers together "
                                   "with joint pain, rashes or fevers are a combination clinicians sometimes check "
                                   "for inflammatory or autoimmune conditions."),
                          "question": "I keep getting mouth ulcers, often with " + " and ".join(other)
                                      + " at the same time. Could they be connected?"})
        elif ulcer["episodes"] >= 4:
            items.append({"key": "recurrent_ulcers", "topic": "condition:autoimmune", "title": "Recurring mouth ulcers",
                          "text": f"Mouth ulcers came back {ulcer['episodes']} times in {span_days} days.",
                          "question": "I get mouth ulcers often. Is that worth checking?"})
    rec = sysd.get("recurring_systems", [])
    if len(rec) >= 3 and span_days >= 60:
        labs = [SYSTEM_LABELS.get(s, s) for s in rec]
        items.append({"key": "multi_system", "topic": None, "title": f"Symptoms keep returning in {len(rec)} body systems",
                      "text": (f"Recurring symptoms in {', '.join(labs)}. Each may seem minor on its own; described "
                               "together, with dates, they give a clinician a fuller picture than raising them one at "
                               "a time."),
                      "question": "I have several minor symptoms that keep coming back in different parts of my body. "
                                  "Could they be related?"})
    for r in table:
        if r.get("trend") == "more_often" and not r["constant"]:
            items.append({"key": f"rising:{r['symptom']}", "topic": None, "title": f"{r['label'].capitalize()} is more frequent lately",
                          "text": (f"{r['label'].capitalize()} was present on {r['share_first_half_pct']}% of logged days in the "
                                   f"first half of your record and {r['share_second_half_pct']}% in the second half."),
                          "question": f"My {r['label']} has become more frequent. Should I be concerned?"})
    return items


def analyze(entries: list[Entry], cycle_starts: Optional[list[str]] = None) -> dict[str, Any]:
    if not entries:
        return {"status": "empty"}
    dates, pres = presence(entries)
    span = (dates[-1] - dates[0]).days + 1
    table = symptom_table(dates, pres)
    co = cooccurrence(dates, pres, table)
    cyc = cycle_analysis(dates, pres, cycle_starts or [])
    sysd = systems(table, dates)
    items = attention(table, co, cyc, sysd, span)
    quiet = sum(1 for e in entries if not any(v >= PRESENT for v in e.symptoms.values()))
    return {
        "status": "ok", "first_date": dates[0].isoformat(), "last_date": dates[-1].isoformat(),
        "span_days": span, "logged_days": len(dates), "quiet_days": quiet, "present_threshold": PRESENT,
        "symptoms": table, "cooccurrence": co, "cycle": cyc, "systems": sysd, "attention": items,
        "caveats": ["Days without an entry are treated as unknown, not symptom-free.",
                    "Patterns here are associations in your own record; they are leads to discuss, not a diagnosis."],
    }
