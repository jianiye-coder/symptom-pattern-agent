import datetime as dt

from spa import as_needed, supplements, synth
from spa.agents.orchestrator import route
from spa.models import Entry


def by_name(entries):
    return {i["name"]: i for i in as_needed.analyze(entries)["as_needed"]}


def test_planted_cream_is_credited_and_moisturizer_is_not():
    e, _ = synth.generate_with_meta("eczema", 10)  # the demo diary
    r = by_name(e)
    assert r["tacrolimus"]["verdict"] == "seems_to_help"
    main = next(x for x in r["tacrolimus"]["results"] if x["symptom"] == "eczema")
    assert main["effect"] <= -1 and main["ci95"][1] < 0
    assert r["moisturizer"]["verdict"] != "seems_to_help"


def test_no_effect_diaries_are_not_credited():
    # treatments are used more on worse days in these diaries, so a naive comparison would be biased
    credited = 0
    for seed in range(5):
        e, _ = synth.generate_with_meta("eczema_null", seed)
        credited += sum(i.get("verdict") == "seems_to_help" for i in by_name(e).values())
    assert credited == 0


def test_too_few_uses_and_daily_treatments():
    start = dt.date(2026, 1, 1)
    entries = [Entry(date=start + dt.timedelta(days=i), symptoms={"eczema": 6 if i % 5 == 0 else 2},
                     meds=["vitamin d"] + (["hydrocortisone"] if i in (0, 5) else [])) for i in range(40)]
    use = as_needed.usage(entries)
    assert use["hydrocortisone"]["as_needed"] and not use["vitamin d"]["as_needed"]
    r = by_name(entries)
    assert r["hydrocortisone"]["verdict"] == "too_early"
    assert "vitamin d" not in r
    # the daily supplement still goes through before/since; the occasional cream does not
    names = {x["name"] for x in supplements.analyze(entries, [])["supplements"]}
    assert "vitamin d" in names and "hydrocortisone" not in names


def test_daily_treatment_does_not_count_as_used_together():
    e, _ = synth.generate_with_meta("eczema", 10)
    e = [x.model_copy(update={"meds": x.meds + ["probiotic"]}) for x in e]
    assert by_name(e)["tacrolimus"]["used_with"] == []


def test_routing_for_treatment_questions():
    assert route("Does tacrolimus help?") == "review"
    assert route("Is the moisturizer doing anything?") == "review"
    assert route("did magnesium help?") == "qa"  # the Q&A harness keeps the before/after tool
