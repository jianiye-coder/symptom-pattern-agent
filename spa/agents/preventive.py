"""Preventive-care agent: reviews the plan items the person started (were they followed? did flares
change?) and gives a short outlook for tomorrow from the patterns their own data supports.

Adherence is measured from the log against each item's rule (e.g. exertion <= 6). Effect compares the
flare rate on logged days since the start with the 28 days before, with a bootstrap 95% interval;
fewer than 7 days on either side is reported as "too early".
"""
from __future__ import annotations

import datetime as dt
import random
import re
from typing import Optional

from .. import analysis
from ..models import Entry
from .base import AgentOutput, Workspace, fmt_date

MIN_DAYS = 7
ADHERENCE_OK = 0.7
BEFORE_DAYS = 28


def _field(e: Entry, field: str) -> Optional[float]:
    if field.startswith("context."):
        v = e.context.get(field.split(".", 1)[1])
        return float(v) if isinstance(v, (int, float)) else None
    v = getattr(e, field, None)
    return float(v) if v is not None else None


def followed(e: Entry, rule: dict) -> Optional[bool]:
    t = rule.get("type")
    if t == "max":
        v = _field(e, rule["field"])
        return None if v is None else v <= rule["value"]
    if t == "min":
        v = _field(e, rule["field"])
        return None if v is None else v >= rule["value"]
    if t == "avoid":
        return rule["item"] not in e.foods
    return None


def rate_diff_ci(before: list[bool], after: list[bool], b: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    diffs = []
    for _ in range(b):
        bb = [rng.choice(before) for _ in before]
        aa = [rng.choice(after) for _ in after]
        diffs.append(sum(aa) / len(aa) - sum(bb) / len(bb))
    diffs.sort()
    return round(diffs[int(0.025 * (b - 1))], 3), round(diffs[int(0.975 * (b - 1))], 3)


class PreventiveAgent:
    name = "preventive"

    @staticmethod
    def _asked(message: str, known: list[str]) -> list[str]:
        """Treatments named in the question, canonicalised the same way as diary entries."""
        if not message:
            return []
        from ..extraction import rule_extract

        low = message.lower()
        names = list(dict.fromkeys(rule_extract(message).meds + [k for k in known if k and k.lower() in low]))
        return names

    def review(self, ws: Workspace, iv: dict) -> dict:
        entries = ws.entries()
        out = analysis.outcome_series(entries, ws.flare_def())
        start = dt.date.fromisoformat(iv["start_date"])
        since = [e for e in entries if e.date >= start]
        before = [e for e in entries if start - dt.timedelta(days=BEFORE_DAYS) <= e.date < start]
        res: dict = {"start_date": iv["start_date"], "days_since_start": (ws.today - start).days,
                     "n_logged_since": len(since), "n_logged_before": len(before)}
        checks = [c for c in (followed(e, iv.get("rule", {})) for e in since) if c is not None]
        if checks:
            res["adherence_pct"] = round(100 * sum(checks) / len(checks))
        fb = [out[e.date] for e in before if e.date in out]
        fa = [out[e.date] for e in since if e.date in out]
        if len(fb) < MIN_DAYS or len(fa) < MIN_DAYS:
            res["verdict"] = "too_early"
            res["summary"] = (f"Too early to tell: {len(fa)} logged days since you started "
                              f"(needs {MIN_DAYS}+ on each side).")
            return res
        rb, ra = sum(fb) / len(fb), sum(fa) / len(fa)
        lo, hi = rate_diff_ci(fb, fa, seed=len(fb) * 100 + len(fa))
        res |= {"flare_rate_before_pct": round(100 * rb), "flare_rate_since_pct": round(100 * ra),
                "difference_ci95_pct": [round(100 * lo), round(100 * hi)]}
        if "adherence_pct" in res and res["adherence_pct"] < 100 * ADHERENCE_OK:
            res["verdict"] = "not_followed"
            res["summary"] = (f"Followed on {res['adherence_pct']}% of days, so the result doesn't say much yet. A "
                              "smaller version of the rule may be easier to keep.")
        elif hi < 0:
            res["verdict"] = "helping"
            res["summary"] = (f"Flare days went from {res['flare_rate_before_pct']}% to "
                              f"{res['flare_rate_since_pct']}% of days. That looks like more than chance; keep going.")
        elif lo > 0:
            res["verdict"] = "worse"
            res["summary"] = (f"Flare days went up, from {res['flare_rate_before_pct']}% to "
                              f"{res['flare_rate_since_pct']}% of days. Something else may be going on; worth "
                              "mentioning to your clinician.")
        else:
            res["verdict"] = "no_clear_change"
            res["summary"] = (f"Flare days: {res['flare_rate_before_pct']}% before, {res['flare_rate_since_pct']}% "
                              "since. No clear change yet." + (" After three weeks, consider moving on to the next "
                                                               "experiment." if res["days_since_start"] >= 21 else ""))
        return res

    def outlook(self, ws: Workspace) -> dict:
        """Tomorrow's risk from supported (tier 1) patterns: exposures in the lag window, forecast, cycle."""
        tmr = ws.today + dt.timedelta(days=1)
        by_date = {e.date: e for e in ws.entries()}
        ctx = ws.store.context(ws.user_id)
        reasons = []
        for h in ws.store.hypotheses(ws.user_id):
            if h["tier"] != 1 or h.get("kind") == "discuss" or not h.get("exposure") \
                    or h["status"] in ("ruled_out", "outdated"):
                continue
            exp, lag = h["exposure"], h.get("numbers", {})
            lo, hi = 0, 0
            lt = lag.get("lag_text", "")
            nums = [int(x) for x in re.findall(r"\d+", lt)]
            if "same day" in lt:
                lo = hi = 0
            elif nums:
                lo, hi = min(nums), max(nums)
            fn = analysis.CONTEXT_EXPOSURES.get(exp)
            for k in range(lo, hi + 1):
                d = tmr - dt.timedelta(days=k)
                e = by_date.get(d)
                c = (e.context if e else {}) | ctx.get(d.isoformat(), {})
                hit = False
                if fn:
                    hit = bool(fn(c))
                elif e and exp == "high_exertion":
                    hit = e.exertion is not None and e.exertion >= analysis.HIGH_EXERTION
                elif e and exp == "short_sleep":
                    hit = e.sleep_hours is not None and e.sleep_hours < analysis.SHORT_SLEEP
                elif e and exp.startswith("food:"):
                    hit = exp.split(":", 1)[1] in e.foods
                if hit:
                    when = "tomorrow (forecast)" if d == tmr else fmt_date(d)
                    reasons.append({"exposure": exp, "date": d.isoformat(),
                                    "text": f"{analysis.exposure_label(exp)} on {when}",
                                    "rate_exposed_pct": lag.get("rate_exposed_pct"),
                                    "rate_unexposed_pct": lag.get("rate_unexposed_pct")})
                    break
        return {"date": tmr.isoformat(), "level": "higher" if reasons else "usual", "reasons": reasons}

    def run(self, ws: Workspace, message: str = "") -> AgentOutput:
        writes, reviews = [], []
        for iv in ws.store.interventions(ws.user_id):
            if iv["status"] not in ("active", "done") or not iv.get("start_date"):
                continue
            r = self.review(ws, iv)
            ws.store.set_intervention_status(ws.user_id, iv["id"], iv["status"], {"outcome": r})
            reviews.append({"id": iv["id"], "title": iv["title"], **r})
            writes.append(f"Reviewed: {iv['title']} ({r['verdict'].replace('_', ' ')})")
        from .. import supplements as supp_mod

        from .. import as_needed as occ_mod

        supp = supp_mod.analyze(ws.entries(), ws.profile().get("supplements", []), ws.today)["supplements"]
        declared = {r["name"] for r in ws.profile().get("supplements", [])}
        occ = [x for x in occ_mod.analyze(ws.entries())["as_needed"] if x["name"] not in declared]
        out = self.outlook(ws)
        ws.log(self.name, "review", str(len(reviews)), {"verdicts": [r["verdict"] for r in reviews],
                                                         "outlook": out["level"]})
        asked = self._asked(message, [x["name"] for x in supp] + [x["name"] for x in occ]
                            + [r["name"] for r in ws.profile().get("supplements", [])])
        if asked:  # "does tacrolimus help?": answer that, nothing else
            lines = []
            for name in asked:
                hit = [f"**{x['name'].capitalize()}** (used when needed): {x['summary']}" for x in occ if x["name"] == name]
                hit += [f"**{x['name'].capitalize()}**: {x['summary']}" + (f" {x['note']}" if x.get("note") else "")
                        for x in supp if x["name"] == name]
                lines += hit or [f"Nothing about **{name}** is in your diary yet. Mention it on the days you use it "
                                 f"(“used {name}”), or add it under Treatments with the date you started, and the "
                                 "notebook can start comparing."]
            lines.append("This describes your own record only. It never suggests starting, stopping or changing a "
                         "treatment; talk to your clinician about that.")
            return AgentOutput(agent=self.name, title="Is it working?", text="\n".join(lines), writes=writes,
                               data={"reviews": reviews, "outlook": out, "supplements": supp, "as_needed": occ,
                                     "asked": asked})
        lines = []
        if out["level"] == "higher":
            lines.append(f"**Tomorrow ({fmt_date(out['date'])}): higher risk than usual.** "
                         + "; ".join(r["text"] + (f" (a flare followed {r['rate_exposed_pct']:g}% of such days vs "
                                                  f"{r['rate_unexposed_pct']:g}% otherwise)"
                                                  if r.get("rate_exposed_pct") is not None else "")
                                     for r in out["reasons"]) + ". Consider keeping it lighter.")
        else:
            lines.append(f"Tomorrow ({fmt_date(out['date'])}): nothing in your known patterns points to a flare.")
        for r in reviews:
            lines.append(f"- {r['title']}: {r['summary']}")
        if not reviews:
            lines.append("No plan items started yet. Start one from the plan and it will be reviewed here.")
        for x in supp:
            lines.append(f"- {x['name'].capitalize()}: {x['summary']}" + (f" {x['note']}" if x.get("note") else ""))
        for x in occ:
            lines.append(f"- {x['name'].capitalize()} (used when needed): {x['summary']}")
        return AgentOutput(agent=self.name, title="Review & outlook", text="\n".join(lines), writes=writes,
                           data={"reviews": reviews, "outlook": out, "supplements": supp, "as_needed": occ})
