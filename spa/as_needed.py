"""Does a treatment used only when needed (a cream on bad-skin days, a painkiller on headache days) help?

A before/since comparison doesn't fit: the treatment isn't "started" once, it is used on the worst days.
Two biases make a naive comparison misleading:
* confounding by indication: it is used on worse days, so days with it look worse;
* regression to the mean: a bad day tends to be followed by a better one anyway.

So the notebook compares like with like. For a target symptom S (the one most often present when the
treatment is used):
* index days are logged days with S >= PRESENT (every one; follow-up windows overlap, which the
  permutation test below has been checked against on diaries with no real effect, see
  evals/as_needed_study.py);
* "used" index days have the treatment logged that day; "not used" ones have it logged neither that day
  nor the next (a next-day application would contaminate the comparison);
* the outcome is the change in S from the index day to two days later (that day must be logged);
* the effect is the difference in change, used minus not used, adjusted for index-day severity by least
  squares (change ~ used + index severity), so worse days are compared with worse days;
* both groups must overlap in severity (at least MIN_OVERLAP of each inside the common range);
* significance: permutation test shuffling the used/not-used labels within severity bands (4-5, 6-7,
  8-10); Benjamini-Hochberg across all (treatment, symptom) pairs; a 95% bootstrap interval.

It describes what happened in the person's own record and never suggests starting, stopping or changing
a treatment.
"""
from __future__ import annotations

import datetime as dt
import random
import statistics
from typing import Any, Optional

from .analysis import _bh
from .longitudinal import PRESENT
from .models import Entry
from .taxonomy import label_of

FOLLOW_DAYS = (2,)            # outcome = the symptom two days later (that day must be logged)
FOLLOW_MAX = max(FOLLOW_DAYS)
MIN_EACH = 6                  # index days needed in each group (used / not used), within comparable bands
MIN_USE_DAYS = 4              # mentions before a treatment is analysed at all
AS_NEEDED_MAX_SHARE = 0.7     # used on fewer than 70% of logged days since first mention -> "as needed"
TARGET_MIN_SHARE = 0.4        # a symptom must be present on >= 40% of use days to be a target
BANDS = ((4, 5), (6, 7), (8, 10))
ALPHA = 0.05
MIN_EFFECT = 1.0              # points on the 0-10 scale; smaller differences are not called a difference
TOGETHER_SHARE = 0.85         # another treatment used on >= 85% of the same days -> can't be separated
SPACING = 1                   # every qualifying bad day is an index day
PERMUTATIONS = 2000


def usage(entries: list[Entry]) -> dict[str, dict[str, Any]]:
    """Per treatment in the diary: days used, logged days since first use, share, and whether it is as-needed."""
    out: dict[str, dict[str, Any]] = {}
    for m in sorted({m for e in entries for m in e.meds}):
        used = [e.date for e in entries if m in e.meds]
        since = sum(1 for e in entries if e.date >= used[0])
        share = len(used) / since if since else 0.0
        out[m] = {"name": m, "days_used": len(used), "first_used": used[0].isoformat(),
                  "last_used": used[-1].isoformat(), "logged_days_since_first": since,
                  "share_pct": round(100 * share), "as_needed": since >= 5 and share < AS_NEEDED_MAX_SHARE}
    return out


def _band(v: int) -> Optional[int]:
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= v <= hi:
            return i
    return None


def _solve(A: list[list[float]], y: list[float]) -> Optional[list[float]]:
    """Least squares via the normal equations (Gaussian elimination with partial pivoting)."""
    k = len(A[0])
    M = [[sum(r[i] * r[j] for r in A) for j in range(k)] + [sum(r[i] * v for r, v in zip(A, y))] for i in range(k)]
    for c in range(k):
        piv = max(range(c, k), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-9:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(k):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * z for x, z in zip(M[r], M[c])]
    return [M[i][k] / M[i][i] for i in range(k)]


def _effect(rows: list[tuple]) -> Optional[float]:
    """Coefficient of `used` in change ~ used + index severity + other as-needed treatments used that day.
    rows: (band, used, change, index, others...)."""
    if len(rows) < 4 + (len(rows[0]) - 4):
        return None
    A = [[1.0, 1.0 if r[1] else 0.0, r[3], *map(float, r[4:])] for r in rows]
    beta = _solve(A, [r[2] for r in rows])
    return None if beta is None else beta[1]


MIN_OVERLAP = 3


def cap_(t: str) -> str:
    return t[:1].upper() + t[1:]


def _index_rows(entries: list[Entry], med: str, sym: str, others: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    by = {e.date: e for e in entries}
    rows, last = [], None
    for e in entries:
        v = e.symptoms.get(sym, 0)
        if v < PRESENT or (last is not None and (e.date - last).days < SPACING):
            continue
        nxt = by.get(e.date + dt.timedelta(days=1))
        used = med in e.meds
        if not used and nxt is not None and med in nxt.meds:
            continue  # applied the next day: neither clean "used" nor clean "not used"
        follow = next((by[e.date + dt.timedelta(days=k)] for k in FOLLOW_DAYS if e.date + dt.timedelta(days=k) in by),
                      None)
        if follow is None:
            continue
        last = e.date
        rows.append({"date": e.date.isoformat(), "used": used, "index": v,
                     "follow": follow.symptoms.get(sym, 0), "band": _band(v),
                     "others": tuple(o in e.meds for o in others)})
    return rows


def test(entries: list[Entry], med: str, sym: str, seed: int = 0, others: tuple[str, ...] = ()) -> dict[str, Any]:
    rows = [r for r in _index_rows(entries, med, sym, others) if r["band"] is not None]
    used = [r for r in rows if r["used"]]
    notu = [r for r in rows if not r["used"]]
    base = {"symptom": sym, "label": label_of(sym), "n_used": len(used), "n_not_used": len(notu),
            "index_days": [r["date"] for r in used][:40]}
    lo_c = max(min((r["index"] for r in used), default=11), min((r["index"] for r in notu), default=11))
    hi_c = min(max((r["index"] for r in used), default=-1), max((r["index"] for r in notu), default=-1))
    overlap = (sum(lo_c <= r["index"] <= hi_c for r in used), sum(lo_c <= r["index"] <= hi_c for r in notu))
    data = [(r["band"], r["used"], float(r["follow"] - r["index"]), float(r["index"]), *r["others"]) for r in rows]
    # drop covariates that never vary (they make the fit singular)
    keep = [j for j in range(4, len(data[0]) if data else 4) if len({row[j] for row in data}) > 1]
    data = [row[:4] + tuple(row[j] for j in keep) for row in data]
    eff = _effect(data)
    if eff is None or len(used) < MIN_EACH or len(notu) < MIN_EACH or min(overlap) < MIN_OVERLAP:
        return base | {"status": "not_enough", "p_value": None, "overlap": list(overlap)}
    rng = random.Random(f"{med}:{sym}:{seed}")
    bands = [[i for i, row in enumerate(data) if row[0] == k] for k in range(len(BANDS))]
    labels = [row[1] for row in data]
    hits = 0
    for _ in range(PERMUTATIONS):
        perm = labels[:]
        for idx in bands:
            vals = [perm[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                perm[i] = v
        e2 = _effect([(row[0], perm[i], *row[2:]) for i, row in enumerate(data)])
        hits += e2 is not None and abs(e2) >= abs(eff) - 1e-9
    p = (hits + 1) / (PERMUTATIONS + 1)
    groups = [[row for row in data if row[1]], [row for row in data if not row[1]]]
    boots = []
    for _ in range(1000):
        e3 = _effect([rng.choice(g) for g in groups for _ in g])
        if e3 is not None:
            boots.append(e3)
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    return base | {
        "status": "ok", "effect": round(eff, 2), "ci95": [round(lo, 2), round(hi, 2)], "p_value": p,
        "overlap": list(overlap),
        "mean_change_used": round(statistics.fmean(r["follow"] - r["index"] for r in used), 2),
        "mean_change_not_used": round(statistics.fmean(r["follow"] - r["index"] for r in notu), 2),
        "mean_index_used": round(statistics.fmean(r["index"] for r in used), 1),
        "mean_index_not_used": round(statistics.fmean(r["index"] for r in notu), 1),
    }


def _targets(entries: list[Entry], med: str) -> list[str]:
    use = [e for e in entries if med in e.meds]
    counts: dict[str, int] = {}
    for e in use:
        for s, v in e.symptoms.items():
            if v >= PRESENT:
                counts[s] = counts.get(s, 0) + 1
    ranked = sorted(counts, key=lambda s: -counts[s])
    return [s for s in ranked if counts[s] >= TARGET_MIN_SHARE * len(use)][:2]


SHORT = {"eczema": "eczema"}


def _phrase(med: str, r: dict) -> str:
    lab = SHORT.get(r["symptom"], r["label"])
    if r["status"] != "ok":
        need = max(0, MIN_EACH - r["n_used"]), max(0, MIN_EACH - r["n_not_used"])
        parts = []
        if need[0]:
            parts.append(f"{need[0]} more bad {lab} days when you used it")
        if need[1]:
            parts.append(f"{need[1]} more when you didn't")
        return (f"Not enough to tell yet: the notebook needs about {' and '.join(parts) or 'a few more comparable days'}, "
                f"each with the day two days later logged too.")
    u, n = r["mean_change_used"], r["mean_change_not_used"]
    fmt = lambda x: f"{abs(x):.1f} points {'lower' if x < 0 else 'higher'}" if abs(x) >= 0.05 else "about the same"  # noqa: E731
    eff = r["effect"] if abs(r["effect"]) >= 0.05 else 0.0
    return (f"Two days after a bad {lab} day when you used {med}, {lab} was {fmt(u)} ({r['n_used']} times); after "
            f"similar days without it, {fmt(n)} ({r['n_not_used']} times). Allowing for how bad each day was to "
            f"begin with, the difference is {'about 0' if eff == 0 else f'{eff:+.1f}'} points (95% interval {r['ci95'][0]:+.1f} to {r['ci95'][1]:+.1f}).")


def analyze(entries: list[Entry], names: Optional[list[str]] = None) -> dict[str, Any]:
    """As-needed treatments in the diary (or `names`), each tested against its 1-2 target symptoms."""
    use = usage(entries)
    meds = names if names is not None else [m for m, u in use.items() if u["as_needed"]]
    out, tests = [], []
    for m in meds:
        u = use.get(m)
        if not u:
            continue
        item = dict(u)
        if u["days_used"] < MIN_USE_DAYS:
            item |= {"status": "too_early", "verdict": "too_early", "results": [],
                     "summary": f"Used on {u['days_used']} logged days so far. A few more uses and the notebook can start comparing."}
            out.append(item)
            continue
        days = {e.date for e in entries if m in e.meds}
        together = []
        for o, uo in use.items():
            if o == m or not uo["as_needed"]:  # a daily treatment is on used and not-used days alike
                continue
            both = sum(1 for e in entries if m in e.meds and o in e.meds)
            if both >= TOGETHER_SHARE * len(days):
                together.append(o)
        item["used_with"] = together
        others = tuple(o for o, uo in use.items() if o != m and uo["as_needed"] and o not in together)
        res = [test(entries, m, s, seed=len(entries), others=others) for s in _targets(entries, m)]
        item["results"] = res
        tests += [r for r in res if r["status"] == "ok"]
        out.append(item)
    for r, pa in zip(tests, _bh([r["p_value"] for r in tests])):
        r["p_adjusted"] = float(f"{pa:.2g}")
        r["p_value"] = float(f"{r['p_value']:.2g}")
        r["finding"] = ("lower_after_use" if r["effect"] <= -MIN_EFFECT else "higher_after_use"
                        if r["effect"] >= MIN_EFFECT else "no_clear_difference") if pa < ALPHA else "no_clear_difference"
    for item in out:
        if item.get("status") == "too_early":
            continue
        res = item["results"]
        if not res:
            item |= {"status": "no_target", "verdict": "no_target",
                     "summary": f"No symptom shows up often enough on the days you use {item['name']} to compare."}
            continue
        ok = [r for r in res if r["status"] == "ok"]
        helped = [r for r in ok if r.get("finding") == "lower_after_use"]
        worse = [r for r in ok if r.get("finding") == "higher_after_use"]
        if not ok:
            verdict = "not_enough"
        elif helped and item["used_with"]:
            verdict = "confounded"
        elif helped:
            verdict = "seems_to_help"
        elif worse:
            verdict = "worse_after"
        else:
            verdict = "no_clear_difference"
        main = ok[0] if ok else res[0]
        summary = _phrase(item["name"], main)
        rest = [r for r in ok if r is not main and r.get("finding") == main.get("finding")]
        if rest:
            summary += f" {', '.join(cap_(r['label']) for r in rest)} showed the same."
        if verdict == "seems_to_help":
            summary += " That is a clear difference in your record."
        elif verdict == "no_clear_difference":
            summary += " That is within what chance alone would produce, so the notebook can't say it makes a difference."
        elif verdict == "confounded":
            summary += (f" But you usually used it together with {', '.join(item['used_with'])}, so the notebook can't "
                        f"tell which one made the difference.")
        elif verdict == "worse_after":
            summary += " Symptoms were clearly higher afterwards in your record. Worth mentioning to your clinician."
        item |= {"status": "ok" if ok else "not_enough", "verdict": verdict, "summary": summary}
    return {"as_needed": out, "method": {
        "follow_days": list(FOLLOW_DAYS), "min_each": MIN_EACH, "bands": [list(b) for b in BANDS],
        "caveats": [
            "Compared only with bad days of similar severity when you didn't use it, which removes the most "
            "obvious bias (using it on the worst days) but not everything: other things you did on those days "
            "could differ too.",
            "Each comparison needs the day two days later to be logged, so gaps in the diary reduce what can be said.",
        ]}}
