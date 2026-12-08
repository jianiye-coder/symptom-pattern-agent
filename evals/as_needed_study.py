"""As-needed treatment study (tools only, no LLM): how often the notebook credits a cream used on bad-skin days
when it really works, and how often it credits one that does nothing.

    python -m evals.as_needed_study               # 200 diaries per persona and length; writes evals/results/as_needed.{json,md}
    python -m evals.as_needed_study --seeds 50

Personas (spa/synth.py): `eczema` (tacrolimus makes flares settle faster; moisturizer does nothing) and
`eczema_null` (neither does anything). Both use the treatments more on worse days, so a naive comparison would
be biased. Seeds 1000+ are disjoint from the fixtures and the demo diary.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

from spa import as_needed, supplements, synth

from .run import RESULTS

LENGTHS = (150, 300)


def study(n: int) -> dict:
    out: dict = {}
    for days in LENGTHS:
        for persona in ("eczema", "eczema_null"):
            c = {"tac_helps": 0, "moist_helps": 0, "any_worse": 0, "tac_not_enough": 0, "before_since_credit": 0}
            for s in range(1000, 1000 + n):
                e, _ = synth.generate_with_meta(persona, s, days=days)
                r = {i["name"]: i for i in as_needed.analyze(e)["as_needed"]}
                c["tac_helps"] += r.get("tacrolimus", {}).get("verdict") == "seems_to_help"
                c["moist_helps"] += r.get("moisturizer", {}).get("verdict") == "seems_to_help"
                c["any_worse"] += any(i.get("verdict") == "worse_after" for i in r.values())
                c["tac_not_enough"] += r.get("tacrolimus", {}).get("verdict") in ("not_enough", "too_early")
                # as-needed treatments must not also be run through the before/since comparison
                sup = supplements.analyze(e, [])["supplements"]
                c["before_since_credit"] += any(x["name"] in ("tacrolimus", "moisturizer") for x in sup)
            out[f"{persona}:{days}"] = {k: round(v / n, 3) for k, v in c.items()}
    return {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "n_per_cell": n,
            "rates": out}


ROWS = [
    ("Tacrolimus credited (“seems to help”)", "tac_helps", "planted effect", "false finding"),
    ("Moisturizer credited", "moist_helps", "false finding", "false finding"),
    ("Any treatment called “worse after”", "any_worse", "false finding", "false finding"),
    ("Tacrolimus: not enough comparable days yet", "tac_not_enough", "-", "-"),
    ("Also sent through the before/since comparison", "before_since_credit", "should be 0", "should be 0"),
]


def to_markdown(r: dict) -> str:
    out = [f"As-needed treatment study, {r['n_per_cell']} synthetic diaries per cell (tools only).", "",
           "| Check | " + " | ".join(f"`{p}` {d} days" for d in LENGTHS for p in ("eczema", "eczema_null")) + " |",
           "|---|" + "---|" * (2 * len(LENGTHS))]
    for label, k, _, _ in ROWS:
        out.append(f"| {label} | " + " | ".join(f"{r['rates'][f'{p}:{d}'][k]:.0%}" for d in LENGTHS
                                              for p in ("eczema", "eczema_null")) + " |")
    out.append("")
    out.append("In `eczema` only tacrolimus works; in `eczema_null` nothing does. Every “credited” count except "
               "tacrolimus in `eczema` is a false finding.")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    r = study(ap.parse_args().seeds)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "as_needed.json").write_text(json.dumps(r, indent=2))
    (RESULTS / "as_needed.md").write_text(to_markdown(r))
    print(to_markdown(r))


if __name__ == "__main__":
    main()
