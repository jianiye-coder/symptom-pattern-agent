"""Doctor-visit report: one printable page that summarizes the log for an appointment.

Built entirely from the deterministic tools, the memory store and the user's flagged days. No LLM is
involved, so every number in it is grounded by construction. The report describes the data; it does not
diagnose or advise, and it says what the data cannot show.

(Idea borrowed from "doctor-ready summary" symptom trackers such as Silent Symptom, which compile a log
into a clinical-style report. This version adds the pattern statistics, before/after comparisons with
intervals, what the patient told the agent, and red-flag mentions, and keeps every claim traceable.)
"""
from __future__ import annotations

import datetime as dt
import html
from typing import Any, Optional

from . import analysis, longitudinal, safety
from .models import Entry, Fact
from .taxonomy import SYSTEM_LABELS

DISCLAIMER = (
    "Generated from patient-reported, self-tracked data by a pattern-screening tool. It is not a diagnosis. "
    "Associations in self-tracking data are not proof of cause, and no medication change is suggested."
)


def build(entries: list[Entry], facts: list[Fact], flags: list[dict], flare_def: Optional[dict] = None,
          ignore: Optional[list[str]] = None, today: Optional[dt.date] = None,
          cycle_starts: Optional[list[str]] = None, hypotheses: Optional[list[dict]] = None,
          questions: Optional[list[str]] = None, profile: Optional[dict] = None,
          supplements: Optional[list[dict]] = None, as_needed: Optional[list[dict]] = None) -> dict[str, Any]:
    fd = flare_def or analysis.DEFAULT_FLARE
    today = today or dt.date.today()
    by_date = {e.date.isoformat(): e for e in entries}
    summary = analysis.data_summary(entries, fd)
    progress = analysis.logging_progress(entries, today)
    if not entries:
        return {"generated": today.isoformat(), "empty": True, "summary": summary, "progress": progress,
                "disclaimer": DISCLAIMER}

    flagged = []
    for f in flags:
        e = by_date.get(f["date"])
        flagged.append({"date": f["date"], "note": f.get("note", ""),
                        "symptoms": e.symptoms if e else {}, "sleep_hours": e.sleep_hours if e else None,
                        "exertion": e.exertion if e else None, "log_text": (e.raw_text or e.notes) if e else "",
                        "logged": e is not None})

    patterns = analysis.find_flare_precursors(entries, fd, ignore=ignore)
    trend = analysis.recent_change(entries, fd.get("symptom"))

    meds = []
    occasional = {x["name"] for x in (as_needed or [])}
    for med in sorted({m for e in entries for m in e.meds} - occasional):
        r = analysis.compare_before_after(entries, med)
        meds.append(r)

    red = []
    for e in entries:
        text = " ".join(t for t in (e.raw_text, e.notes) if t)
        fl = safety.red_flags(text)
        if fl:
            red.append({"date": e.date.isoformat(), "flags": fl, "text": text[:200]})

    told = {c: [{"id": f.id, "statement": f.statement, "since": f.created_at[:10],
                 "quote": f.provenance.get("user_quote")} for f in facts if f.category == c]
            for c in ("trigger_confirmed", "tried_stopped", "tried_ongoing", "preference", "context")}
    suspected = [{"id": f.id, "statement": f.statement, "evidence_run": f.provenance.get("run_id"),
                  "p_adjusted": f.provenance.get("p_adjusted")} for f in facts if f.category == "trigger_suspected"]

    lon = longitudinal.analyze(entries, cycle_starts or [])
    discuss = [h for h in (hypotheses or []) if h.get("kind") == "discuss" and h.get("status") != "ruled_out"]
    if not discuss:  # report opened before Insights ever ran: use the analysis directly
        discuss = [{"title": a["title"], "statement": a["text"], "question": a["question"], "papers": []}
                   for a in lon.get("attention", [])]
    drivers = [h for h in (hypotheses or []) if h.get("kind") != "discuss" and h.get("tier") == 1
               and h.get("status") not in ("ruled_out", "outdated")]
    qs = list(questions or []) or [h["question"] for h in discuss if h.get("question")]
    return {
        "generated": today.isoformat(),
        "empty": False,
        "profile": {k: v for k, v in (profile or {}).items() if k in ("condition", "age_range", "display_name")},
        "longitudinal": lon,
        "discuss": discuss,
        "drivers": drivers,
        "questions": qs + [f"I take {x['name']}. Could it affect any blood tests I'm having?" for x in (supplements or [])
                           if x.get("note") and "blood test" in x["note"]],
        "supplements": supplements or [],
        "as_needed": as_needed or [],
        "summary": summary,
        "progress": progress,
        "flagged_days": flagged,
        "recent_change": trend,
        "patterns": patterns,
        "medications": meds,
        "red_flag_mentions": red,
        "patient_reported": told,
        "agent_suspected": suspected,
        "disclaimer": DISCLAIMER,
    }


# ----------------------------------------------------------------------------- rendering
def timeline_svg(lon: dict, width: int = 860) -> str:
    """Dot matrix: one row per symptom (grouped by body system), one dot per day it was present.
    Shaded bands mark the perimenstrual window around each logged period start."""
    if lon.get("status") != "ok":
        return ""
    rows = [s for s in lon["symptoms"] if not s["constant"]]
    rows.sort(key=lambda s: (list(SYSTEM_LABELS).index(s["system"]) if s["system"] in SYSTEM_LABELS else 99,
                             -s["days_present"]))
    if not rows:
        return ""
    d0, d1 = dt.date.fromisoformat(lon["first_date"]), dt.date.fromisoformat(lon["last_date"])
    span = max(1, (d1 - d0).days)
    left, top, rh = 215, 22, 18
    plot_w = width - left - 16
    h = top + rh * len(rows) + 28
    x = lambda d: left + ((dt.date.fromisoformat(d) if isinstance(d, str) else d) - d0).days / span * plot_w  # noqa
    o = [f"<svg class='timeline' viewBox='0 0 {width} {h}' width='100%' role='img' "
         "aria-label='Symptom timeline by body system'>"]
    for st in lon.get("cycle", {}).get("starts", []):
        sd = dt.date.fromisoformat(st)
        a, b = max(d0, sd - dt.timedelta(days=2)), min(d1, sd + dt.timedelta(days=3))
        if b >= d0 and a <= d1:
            o.append(f"<rect x='{x(a):.1f}' y='{top - 4}' width='{max(2, x(b) - x(a) + 3):.1f}' "
                     f"height='{rh * len(rows) + 4}' class='tl-cycle'/>")
            o.append(f"<text x='{x(sd):.1f}' y='{top - 8}' class='tl-cyc-label'>period</text>")
    prev = None
    for i, s in enumerate(rows):
        y = top + i * rh + rh / 2
        if s["system"] != prev:
            if prev is not None:
                o.append(f"<line x1='8' x2='{width - 8}' y1='{top + i * rh}' y2='{top + i * rh}' class='tl-sep'/>")
            o.append(f"<text x='8' y='{y + 4:.1f}' class='tl-sys'>{_e(s['system_label'])}</text>")
            prev = s["system"]
        o.append(f"<text x='{left - 8}' y='{y + 4:.1f}' class='tl-label' text-anchor='end'>{_e(s['label'])}</text>")
        o.append(f"<line x1='{left}' x2='{left + plot_w}' y1='{y:.1f}' y2='{y:.1f}' class='tl-row'/>")
        for d in s["dates"]:
            o.append(f"<circle cx='{x(d):.1f}' cy='{y:.1f}' r='3.6' class='tl-dot'><title>{_e(s['label'])}, "
                     f"{_e(d)}</title></circle>")
    yb = top + rh * len(rows) + 16
    m = dt.date(d0.year, d0.month, 1)
    while m <= d1:
        if m >= d0:
            o.append(f"<text x='{x(m):.1f}' y='{yb}' class='tl-axis' text-anchor='middle'>{m.strftime('%b')}</text>")
        m = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    o.append("</svg>")
    return "".join(o)


def _top_html(r: dict) -> list[str]:
    out: list[str] = []
    if r.get("discuss"):
        out.append("<section class='discuss'><h2>Worth discussing</h2><p class='small muted'>Patterns found in the "
                   "patient's own record. They are questions for a clinician, not conclusions.</p><ul>")
        for h in r["discuss"]:
            refs = ", ".join(f"<a href='{_e(p['url'])}'>{_e(p['cite'])}</a>" for p in h.get("papers", [])[:2]
                             if p.get("url"))
            out.append(f"<li><b>{_e(h['title'])}.</b> {_e(h['statement'])}"
                       + (f" <span class='refs'>Background: {refs}</span>" if refs else "") + "</li>")
        out.append("</ul></section>")
    if r.get("questions"):
        out.append("<section><h2>Questions the patient would like to ask</h2><ol>"
                   + "".join(f"<li>{_e(q)}</li>" for q in r["questions"]) + "</ol></section>")
    return out


def _longterm_html(r: dict) -> list[str]:
    lon = r.get("longitudinal") or {}
    out: list[str] = []
    if lon.get("status") == "ok" and any(not s["constant"] for s in lon["symptoms"]):
        out.append("<section><h2>Symptom timeline</h2>" + timeline_svg(lon)
                   + f"<p class='small muted'>Each dot is a day the symptom was logged (severity "
                     f"{lon['present_threshold']}+ or mentioned without a score). {lon['logged_days']} of "
                     f"{lon['span_days']} days logged; {lon['quiet_days']} logged as nothing notable. Unlogged days are "
                     "unknown.</p>")
        out.append("<table><thead><tr><th>Symptom</th><th>Body system</th><th>Days</th><th>Episodes</th>"
                   "<th>Typical gap</th><th>First / last</th><th>Trend</th></tr></thead><tbody>")
        tw = {"more_often": "more often lately", "less_often": "less often lately", "steady": "steady",
              "not_enough_data": "-"}
        for s in lon["symptoms"]:
            if s["constant"]:
                continue
            gap = f"{s['typical_gap_days']} days" if s.get("typical_gap_days") else "-"
            out.append(f"<tr><td>{_e(s['label'])}</td><td>{_e(s['system_label'])}</td><td>{s['days_present']}</td>"
                       f"<td>{s['episodes']}</td><td>{gap}</td><td>{_e(s['first'])} / {_e(s['last'])}</td>"
                       f"<td>{tw.get(s.get('trend'), '-')}</td></tr>")
        out.append("</tbody></table>")
        pairs = lon["cooccurrence"]["pairs"]
        if pairs:
            out.append("<h3>Symptoms that tend to appear together</h3><table><thead><tr><th>When this appears</th>"
                       f"<th>This follows within {lon['cooccurrence']['window_days']} days</th><th>Observed</th>"
                       "<th>On other days</th><th>Adjusted p</th></tr></thead><tbody>")
            for p in pairs:
                out.append(f"<tr><td>{_e(p['labels'][0])}</td><td>{_e(p['labels'][1])}</td>"
                           f"<td>{p['with_b_nearby']}/{p['episodes_a']} ({p['share_pct']}%)</td><td>{p['chance_pct']}%"
                           f"</td><td>{_p(p['p_adjusted'])}</td></tr>")
            out.append("</tbody></table>")
        out.append("</section>")
    cyc = lon.get("cycle") or {}
    if cyc.get("status") == "ok":
        out.append("<section><h2>Menstrual cycle</h2><dl class='grid'>"
                   f"<div><dt>Period starts logged</dt><dd>{cyc['n_starts']}</dd></div>")
        if cyc.get("median_length"):
            out.append(f"<div><dt>Cycle length</dt><dd>{cyc['shortest']} to {cyc['longest']} days (median "
                       f"{cyc['median_length']:g})</dd></div><div><dt>Regularity (FIGO)</dt><dd>"
                       f"{_e(cyc.get('regularity', '').replace('_', ' '))}, variation {cyc['variation_days']} days</dd>"
                       f"</div><div><dt>Frequency</dt><dd>{_e(cyc.get('frequency'))}</dd></div>")
        out.append("</dl>")
        cyclic = [t for t in (cyc.get("perimenstrual") or {}).get("symptoms", []) if t["cyclic"]]
        if cyclic:
            out.append("<p>Symptoms concentrated in the perimenstrual window (2 days before to 3 days after a period "
                       "starts): " + "; ".join(f"{_e(t['label'])} {t['in_window']}/{t['days_present']} days in window "
                                                f"vs {t['window_share_pct']}% expected, in {t['cycles_with_symptom']} "
                                                f"cycles (adjusted p {_p(t['p_adjusted'])})" for t in cyclic) + ".</p>")
        out.append("</section>")
    return out


def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _p(x: float) -> str:
    return "&lt; 0.001" if x < 0.001 else f"{x:.3g}"


def _sym(d: dict) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(d.items())) or "-"


def to_html(r: dict, title: str = "Symptom log summary") -> str:
    s, pg = r["summary"], r["progress"]
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{_e(title)}</title>",
           "<meta name='viewport' content='width=device-width, initial-scale=1'>",
           "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;"
           "0,6..72,500;1,6..72,400&family=Public+Sans:wght@400;600&family=IBM+Plex+Mono&display=swap'>",
           "<link rel='stylesheet' href='/static/report.css?v=4'></head><body><article class='report'>",
           "<header><div><h1>Symptom log summary</h1><p class='sub'>For discussion at a medical appointment</p></div>",
           f"<div class='meta'>Generated {_e(r['generated'])}<br><button onclick='window.print()' class='noprint'>"
           "Print / save as PDF</button></div></header>"]
    if r.get("empty"):
        out.append("<p>No entries logged yet.</p></article></body></html>")
        return "".join(out)

    out += _top_html(r)
    out.append("<section><h2>Overview</h2><dl class='grid'>"
               f"<div><dt>Logging period</dt><dd>{_e(s['first_date'])} to {_e(s['last_date'])}</dd></div>"
               f"<div><dt>Days logged</dt><dd>{s['n_days']} ({s['coverage_pct']:g}% of days)</dd></div>"
               f"<div><dt>Flare days</dt><dd>{s['n_flare_days']} <span class='muted'>({_e(s['flare_definition'])})"
               "</span></dd></div>"
               f"<div><dt>Longest gap</dt><dd>{pg['longest_gap_days']} days</dd></div></dl>")
    lon_ok = (r.get("longitudinal") or {}).get("status") == "ok"
    if s["symptoms"] and not lon_ok:  # with the long-term table below, a 0-10 mean table only adds noise
        out.append("<table><thead><tr><th>Symptom (0-10)</th><th>Days rated</th><th>Mean</th><th>Max</th></tr>"
                   "</thead><tbody>")
        for k, v in s["symptoms"].items():
            out.append(f"<tr><td>{_e(k.replace('_', ' '))}</td><td>{v['days']}</td><td>{v['mean']:g}</td>"
                       f"<td>{v['max']}</td></tr>")
        out.append("</tbody></table>")
    if s.get("recent_flare_dates"):
        out.append(f"<p class='small'>Most recent flare days: {_e(', '.join(s['recent_flare_dates']))}</p>")
    out.append("</section>")

    out += _longterm_html(r)

    if r["red_flag_mentions"]:
        out.append("<section class='alert'><h2>Mentions that may need prompt attention</h2><ul>")
        for m in r["red_flag_mentions"]:
            out.append(f"<li><b>{_e(m['date'])}</b>: {_e(', '.join(m['flags']))}. <q>{_e(m['text'])}</q></li>")
        out.append("</ul><p class='small'>Found by keyword screen of the log text; may include negations "
                   "(\"no chest pain\").</p></section>")

    out.append("<section><h2>Days the patient flagged</h2>")
    if r["flagged_days"]:
        out.append("<table><thead><tr><th>Date</th><th>Patient note</th><th>Symptoms</th><th>Sleep</th>"
                   "<th>Exertion</th></tr></thead><tbody>")
        for f in r["flagged_days"]:
            sl = f"{f['sleep_hours']:g} h" if f["sleep_hours"] is not None else "-"
            out.append(f"<tr><td>{_e(f['date'])}</td><td>{_e(f['note']) or '-'}</td><td>{_e(_sym(f['symptoms']))}"
                       f"{'' if f['logged'] else ' (no log entry)'}</td><td>{sl}</td>"
                       f"<td>{_e(f['exertion']) if f['exertion'] is not None else '-'}</td></tr>")
        out.append("</tbody></table>")
    else:
        out.append("<p class='muted'>None. Flag a day on the timeline to include it here.</p>")
    out.append("</section>")

    t = r["recent_change"]
    out.append("<section><h2>Recent change</h2>")
    if t["status"] == "ok":
        word = {"higher_recently": "higher", "lower_recently": "lower", "no_clear_change": "not clearly different"}
        out.append(f"<p>{_e(t['metric'].capitalize())} over the last 14 days ({_e(t['recent_window'][0])} to "
                   f"{_e(t['recent_window'][1])}) was <b>{word[t['verdict']]}</b> than the 28 days before: mean "
                   f"{t['mean_recent']:g} vs {t['mean_prior']:g} (difference {t['difference']:+g}, 95% CI "
                   f"{t['ci95_difference'][0]:+g} to {t['ci95_difference'][1]:+g}).</p>")
    else:
        out.append(f"<p class='muted'>Not enough data: {_e('; '.join(t.get('problems', [])))}.</p>")
    out.append("</section>")

    p = r["patterns"]
    out.append("<section><h2>What tends to come before flares</h2>")
    if p["status"] == "insufficient_data":
        out.append(f"<p class='muted'>Not enough data to screen for patterns: {_e('; '.join(p['problems']))}.</p>")
    elif p["status"] == "no_pattern":
        out.append(f"<p>No exposure stood out after correcting for the {p['tests_run']} exposure/timing combinations "
                   "tested.</p>")
    else:
        out.append("<table><thead><tr><th>Exposure</th><th>Timing</th><th>Flare after exposure</th>"
                   "<th>Flare otherwise</th><th>Difference (95% CI)</th><th>Adjusted p</th></tr></thead><tbody>")
        for f in p["findings"]:
            ci = f["ci95_risk_difference"]
            out.append(f"<tr><td>{_e(f['label'])}</td><td>{_e(f['lag_text'])}</td>"
                       f"<td>{f['flares_after_exposed']}/{f['n_exposed']} ({f['rate_exposed_pct']:g}%)</td>"
                       f"<td>{f['flares_after_unexposed']}/{f['n_unexposed']} ({f['rate_unexposed_pct']:g}%)</td>"
                       f"<td>{f['risk_difference'] * 100:+.0f} pts ({ci[0] * 100:+.0f} to {ci[1] * 100:+.0f})</td>"
                       f"<td>{_p(f['p_adjusted'])}</td></tr>")
        out.append("</tbody></table>")
    if p.get("warnings"):
        out.append(f"<p class='small muted'>{_e(' '.join(p['warnings']))}</p>")
    out.append("</section>")

    if r.get("supplements"):
        out.append("<section><h2>Supplements: before vs. since starting</h2><table><thead><tr><th>Supplement</th>"
                   "<th>Started</th><th>Days compared</th><th>What changed</th></tr></thead><tbody>")
        for x in r["supplements"]:
            out.append(f"<tr><td>{_e(x['name'])}</td><td>{_e(x['started'])}</td><td>{x['n_before']} before / "
                       f"{x['n_since']} since</td><td>{_e(x['summary'])}"
                       + (f"<br><b>Note:</b> {_e(x['note'])}" if x.get("note") else "") + "</td></tr>")
        out.append("</tbody></table><p class='small muted'>Descriptive only. No supplement or medication change is "
                   "suggested.</p></section>")

    shown = [x for x in r.get("as_needed", []) if x.get("verdict") not in ("too_early", "no_target")]
    if shown:
        word = {"seems_to_help": "Settled faster after use", "no_clear_difference": "No clear difference",
                "confounded": "Used together with another treatment", "worse_after": "Higher after use",
                "not_enough": "Not enough comparable days yet"}
        out.append("<section><h2>Treatments used when needed</h2><table><thead><tr><th>Treatment</th><th>Used on</th>"
                   "<th>Result</th><th>Details</th></tr></thead><tbody>")
        for x in shown:
            out.append(f"<tr><td>{_e(x['name'])}</td><td>{x['days_used']} days ({x['share_pct']}% of logged days)</td>"
                       f"<td>{_e(word.get(x['verdict'], x['verdict']))}</td><td>{_e(x['summary'])}</td></tr>")
        out.append("</tbody></table><p class='small muted'>Each bad day when it was used is compared with bad days of "
                   "similar severity when it wasn't, two days later. Descriptive only; no change to any treatment is "
                   "suggested.</p></section>")

    if r["medications"]:
        out.append("<section><h2>Medications and supplements: before vs. during</h2>")
        ok = [m for m in r["medications"] if m.get("status") == "ok"]
        other = [m for m in r["medications"] if m.get("status") != "ok"]
        if ok:
            out.append("<table><thead><tr><th>Name</th><th>Started</th><th>Metric</th><th>Before</th><th>During</th>"
                       "<th>Difference (95% CI)</th></tr></thead><tbody>")
            word = {"lower_after": "lower", "higher_after": "higher", "no_clear_change": "no clear change"}
            for m in ok:
                ci = m["ci95_difference"]
                out.append(f"<tr><td>{_e(m['intervention'])}</td><td>{_e(m['start_date'])}</td><td>{_e(m['metric'])}</td>"
                           f"<td>{m['mean_before']:g} (n={m['n_before']})</td><td>{m['mean_after']:g} (n={m['n_after']})"
                           f"</td><td>{m['difference']:+g} ({ci[0]:+g} to {ci[1]:+g}): {word[m['verdict']]}</td></tr>")
            out.append("</tbody></table>")
        if other:
            out.append("<p class='small muted'>Not enough days before the first logged dose to compare: "
                       f"{_e(', '.join(m['intervention'] for m in other))}.</p>")
        out.append("<p class='small muted'>Before/after comparisons can't separate a treatment from anything else "
                   "that changed at the same time.</p></section>")

    told = r["patient_reported"]
    labels = {"trigger_confirmed": "Triggers the patient is confident about", "tried_stopped": "Tried and stopped",
              "tried_ongoing": "Currently trying", "preference": "How the patient defines a bad day / exclusions",
              "context": "Other context"}
    if any(told.values()) or r["agent_suspected"]:
        out.append("<section><h2>What the patient reported</h2>")
        for c, items in told.items():
            if items:
                out.append(f"<h3>{_e(labels[c])}</h3><ul>")
                for f in items:
                    q = f" <q>{_e(f['quote'])}</q>" if f.get("quote") else ""
                    out.append(f"<li>{_e(f['statement'])}{q} <span class='muted'>(since {_e(f['since'])})</span></li>")
                out.append("</ul>")
        if r["agent_suspected"]:
            out.append("<h3>Patterns the tool suggested (not confirmed by the patient)</h3><ul>")
            for f in r["agent_suspected"]:
                out.append(f"<li>{_e(f['statement'])} <span class='muted'>(adjusted p {_e(f['p_adjusted'])})</span>"
                           "</li>")
            out.append("</ul>")
        out.append("</section>")

    out.append(f"<footer><p>{_e(r['disclaimer'])}</p><p class='muted'>Data completeness: {pg['n_days']} of "
               f"{pg['span_days']} days logged; last entry {_e(pg['last_date'])}.</p></footer>")
    out.append("</article></body></html>")
    return "".join(out)
