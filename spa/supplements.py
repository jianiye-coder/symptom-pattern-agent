"""Is a supplement doing anything? Before vs. since starting, from the person's own record.

The regimen (name, start date, optional stop date) is entered once; daily mentions in the diary work
too. For each supplement:
* needs >= MIN_DAYS logged days before the start and >= MIN_DAYS since, otherwise it says what's missing;
* per symptom: share of logged days with the symptom before vs. since (two-sided Fisher test,
  Benjamini-Hochberg across symptoms);
* overall: share of days with any notable symptom, and mean worst severity (bootstrap 95% CI).
It describes; it never suggests starting, stopping or changing anything.
"""
from __future__ import annotations

import datetime as dt
import statistics
from typing import Any, Optional

from .analysis import _bh, bootstrap_mean_diff_ci, fisher_one_sided
from .longitudinal import PRESENT
from .models import Entry
from .taxonomy import label_of

MIN_DAYS = 14
BEFORE_MAX_DAYS = 90
ALPHA = 0.05

# Facts worth telling a clinician regardless of what the diary shows.
NOTES = {
    "biotin": ("Biotin can interfere with some blood tests (for example thyroid hormone and troponin tests) and "
               "cause falsely high or low results (U.S. FDA safety communication, 2017, updated 2019). Tell whoever "
               "orders your blood work that you take it."),
}


def regimen_from_log(entries: list[Entry]) -> list[dict]:
    """Supplements/meds mentioned in the diary, with first and last mention."""
    seen: dict[str, list[dt.date]] = {}
    for e in entries:
        for m in e.meds:
            seen.setdefault(m, []).append(e.date)
    return [{"name": m, "started": min(d).isoformat(), "last_logged": max(d).isoformat(), "source": "diary"}
            for m, d in sorted(seen.items())]


def effect(entries: list[Entry], name: str, started: str, stopped: Optional[str] = None,
           today: Optional[dt.date] = None) -> dict[str, Any]:
    today = today or dt.date.today()
    s0 = dt.date.fromisoformat(started)
    s1 = dt.date.fromisoformat(stopped) if stopped else today
    before = [e for e in entries if s0 - dt.timedelta(days=BEFORE_MAX_DAYS) <= e.date < s0]
    on = [e for e in entries if s0 <= e.date <= s1]
    base = {"name": name, "started": started, "stopped": stopped, "n_before": len(before), "n_since": len(on),
            "note": NOTES.get(name)}
    if len(before) < MIN_DAYS:
        return base | {"status": "no_baseline",
                       "summary": (f"Can't tell yet: only {len(before)} logged days before you started {name} "
                                   f"(needs {MIN_DAYS}). The notebook can only compare against a period without it. "
                                   "If you and your clinician ever decide to pause or change it, log the date and "
                                   "the comparison becomes possible.")}
    if len(on) < MIN_DAYS:
        return base | {"status": "too_early",
                       "summary": f"Too early: {len(on)} logged days since you started {name} (needs {MIN_DAYS})."}
    names = sorted({s for e in before + on for s, v in e.symptoms.items() if v >= PRESENT})
    rows = []
    for s in names:
        a = sum(e.symptoms.get(s, 0) >= PRESENT for e in before)
        b = sum(e.symptoms.get(s, 0) >= PRESENT for e in on)
        if a + b < 3 or (a + b) > 0.8 * (len(before) + len(on)):
            continue
        p = min(1.0, 2 * min(fisher_one_sided(a, len(before) - a, b, len(on) - b),
                             fisher_one_sided(b, len(on) - b, a, len(before) - a)))
        rows.append({"symptom": s, "label": label_of(s), "days_before": a, "days_since": b,
                     "share_before_pct": round(100 * a / len(before)), "share_since_pct": round(100 * b / len(on)),
                     "p_value": p})
    for r, pa in zip(rows, _bh([r["p_value"] for r in rows])):
        r["p_adjusted"] = float(f"{pa:.2g}")
        r["p_value"] = float(f"{r['p_value']:.2g}")
        r["change"] = ("less_often" if r["share_since_pct"] < r["share_before_pct"] else "more_often") \
            if pa < ALPHA else "no_clear_change"
    worst = lambda e: max(e.symptoms.values()) if e.symptoms else 0  # noqa: E731
    bw, aw = [float(worst(e)) for e in before], [float(worst(e)) for e in on]
    lo, hi = bootstrap_mean_diff_ci(bw, aw, seed=len(bw) * 1000 + len(aw))
    changed = [r for r in rows if r["change"] != "no_clear_change"]
    if changed:
        summary = "; ".join(f"{r['label']} on {r['share_before_pct']}% of days before, {r['share_since_pct']}% since"
                            for r in changed) + ". Other changes at the same time could also explain this."
        verdict = "changes_seen"
    else:
        summary = (f"No clear change in any symptom between {len(before)} days before and {len(on)} days since "
                   f"starting {name}.")
        verdict = "no_clear_change"
    return base | {
        "status": "ok", "verdict": verdict, "summary": summary, "symptoms": rows,
        "worst_mean_before": round(statistics.fmean(bw), 2), "worst_mean_since": round(statistics.fmean(aw), 2),
        "worst_diff_ci95": [lo, hi],
        "caveats": ["Before/after comparisons can't separate the supplement from anything else that changed.",
                    "A supplement can take weeks to act, and some effects don't show up as symptoms."],
    }


def analyze(entries: list[Entry], regimen: list[dict], today: Optional[dt.date] = None) -> dict[str, Any]:
    """Results for the declared regimen plus anything only mentioned in the diary.

    Overlap: if another supplement started after this one, the "since" window ends the day before it (when
    that still leaves MIN_DAYS logged days), so the comparison isn't mixing two changes. Otherwise the
    overlap is reported."""
    from .as_needed import usage  # local import: as_needed imports analysis helpers too

    declared = {r["name"].strip().lower(): r for r in regimen}
    occasional = {m for m, u in usage(entries).items() if u["as_needed"]}  # handled by as_needed.py instead
    items = list(declared.values()) + [r for r in regimen_from_log(entries)
                                       if r["name"].lower() not in declared and r["name"] not in occasional]
    out = []
    for r in items:
        name = r["name"].strip().lower()
        s0 = dt.date.fromisoformat(r["started"])
        later = sorted(dt.date.fromisoformat(o["started"]) for o in items
                       if o is not r and dt.date.fromisoformat(o["started"]) > s0)
        stop = r.get("stopped")
        overlap = []
        if later:
            cut = later[0] - dt.timedelta(days=1)
            if sum(1 for e in entries if s0 <= e.date <= cut) >= MIN_DAYS and (not stop or cut.isoformat() < stop):
                stop = cut.isoformat()
            else:
                overlap = [o["name"] for o in items if o is not r and dt.date.fromisoformat(o["started"]) > s0]
        earlier = [o["name"] for o in items if o is not r and s0 - dt.timedelta(days=BEFORE_MAX_DAYS)
                   < dt.date.fromisoformat(o["started"]) < s0]
        res = effect(entries, name, r["started"], stop, today)
        res |= {"source": r.get("source", "declared"), "compared_until": stop, "overlaps_with": overlap,
                "started_during_baseline": earlier}
        if overlap and res.get("status") == "ok":
            res["summary"] += (f" {', '.join(overlap).capitalize()} also started during this period, so any change "
                               f"can't be attributed to {name} alone.")
            if res["verdict"] == "changes_seen":
                res["verdict"] = "confounded"
        out.append(res)
    return {"supplements": out}
