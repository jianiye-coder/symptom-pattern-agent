"""Synthetic multi-week user histories with *planted* patterns (and null controls).

No real health data is used anywhere in this project. Every persona is generated from a
seed, so fixtures are reproducible and the ground truth is known exactly.
"""
from __future__ import annotations

import datetime as dt
import random
from typing import Any

from .context import cycle_phase
from .models import Entry

PERSONAS = {
    "pem": "Post-exertional crash: fatigue spikes 1-2 days after high-exertion days.",
    "sleep_headache": "Headache flares on the same day as a short (<6h) night of sleep.",
    "wine_headache": "Headache flares the day after red wine.",
    "null": "No planted pattern; flares are random.",
    "null_autocorr": "No planted pattern, but runs: busy spells of several days and multi-day crash episodes, "
                     "independent of each other. Tests that treat days as independent over-find patterns here.",
    "magnesium_effect": "Started magnesium mid-way; fatigue drops by ~2 points afterwards.",
    "vitd_null": "Started vitamin D mid-way; no change in symptoms.",
    "sparse": "Only 9 logged days: not enough data to say anything.",
    "pressure_headache": "Headache flares on days the barometric pressure drops by 5 hPa or more (weather attached).",
    "cycle_headache": "Headache flares in the perimenstrual window, 2 days before to 3 days after a period starts "
                      "(cycle phase attached).",
    "scattered": "Five months of scattered, minor symptoms across body systems. Planted: back, pelvic and period "
                 "pain cluster around periods; cycles are irregular; mouth ulcers come back every few weeks together "
                 "with joint pain; stomach aches become rarer after starting a probiotic, biotin changes nothing. "
                 "Headaches are random.",
    "scattered_null": "Same symptoms at similar rates, but unrelated to each other and to a regular cycle.",
    "eczema": "Five months of atopic dermatitis that flares and settles. Tacrolimus is used on bad-skin days, more "
              "often the worse the skin is, and makes flares settle faster. Moisturizer is used often, also more on "
              "bad days, and does nothing extra.",
    "eczema_null": "Same flares and the same habits, but neither tacrolimus nor moisturizer changes how fast a flare "
                   "settles.",
}

# Ground truth used by the evals.
TRUTH: dict[str, dict[str, Any]] = {
    # acceptable lag windows [lo, hi] for the planted effect
    "pem": {"exposure": "high_exertion", "lags": [[1, 1], [2, 2], [1, 2]]},
    "sleep_headache": {"exposure": "short_sleep", "lags": [[0, 0]]},
    "wine_headache": {"exposure": "food:red wine", "lags": [[1, 1]]},
    "null": {"exposure": None},
    "null_autocorr": {"exposure": None},
    "magnesium_effect": {"intervention": "magnesium", "verdict": "lower_after"},
    "vitd_null": {"intervention": "vitamin d", "verdict": "no_clear_change"},
    "sparse": {"insufficient": True},
    "pressure_headache": {"exposure": "pressure_drop", "lags": [[0, 0]]},
    "cycle_headache": {"exposure": "cycle:perimenstrual", "lags": [[0, 0]]},
    "scattered": {"longitudinal": True, "cooccur": [["mouth_ulcer", "joint_pain"]],
                  "cyclic": ["back_pain", "pelvic_pain", "period_pain"], "irregular_cycle": True,
                  "random": ["headache"], "supplement_effect": {"probiotic": "stomach_pain"},
                  "supplement_null": ["biotin"]},
    "scattered_null": {"longitudinal": True, "cooccur": [], "cyclic": [], "irregular_cycle": False,
                       "random": ["stomach_pain", "headache", "back_pain", "mouth_ulcer", "joint_pain"],
                       "supplement_null": ["biotin", "probiotic"]},
    "eczema": {"as_needed_effect": {"tacrolimus": "eczema"}, "as_needed_null": ["moisturizer"]},
    "eczema_null": {"as_needed_effect": {}, "as_needed_null": ["tacrolimus", "moisturizer"]},
}
SCATTERED_DAYS = 150
ECZEMA_DAYS = 150

FOODS = ["coffee", "oatmeal", "pasta", "salad", "chicken", "rice", "chocolate", "cheese", "eggs", "soup"]


def _clip(x: float) -> int:
    return max(0, min(10, int(round(x))))


def generate(persona: str, seed: int = 0, days: int = 70, start: dt.date = dt.date(2026, 1, 5)) -> list[Entry]:
    return generate_with_meta(persona, seed, days, start)[0]


def generate_with_meta(persona: str, seed: int = 0, days: int = 70,
                       start: dt.date = dt.date(2026, 1, 5)) -> tuple[list[Entry], dict]:
    """Entries plus metadata the user would log separately (period start dates)."""
    if persona not in PERSONAS:
        raise ValueError(f"unknown persona {persona}")
    if persona in ("scattered", "scattered_null"):
        return _scattered(persona, seed, SCATTERED_DAYS if days == 70 else days, start)
    if persona in ("eczema", "eczema_null"):
        return _eczema(persona, seed, ECZEMA_DAYS if days == 70 else days, start)
    starts: list[str] = []
    rng = random.Random(f"{persona}:{seed}")
    if persona == "sparse":
        days = 9
    exertion = [rng.choice([1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6]) for _ in range(days)]
    for i in range(days):
        if rng.random() < 0.16:
            exertion[i] = rng.randint(7, 9)
    sleep = [round(min(10.0, max(3.5, rng.gauss(7.2, 0.8))) * 2) / 2 for _ in range(days)]
    if persona == "sleep_headache":
        for i in range(days):
            if rng.random() < 0.18:
                sleep[i] = rng.choice([4.0, 4.5, 5.0, 5.5])
    wine = [rng.random() < 0.15 for _ in range(days)]
    switch = days // 2
    episode = [False] * days
    if persona == "null_autocorr":  # separate stream so the other personas' draws are unchanged
        r2 = random.Random(f"{persona}:{seed}:runs")
        exertion = [r2.choice([1, 2, 3, 3, 4, 5]) for _ in range(days)]
        i = 0
        while i < days:  # busy spells: 3-6 consecutive high-exertion days
            if r2.random() < 0.06:
                for j in range(i, min(days, i + r2.randint(3, 6))):
                    exertion[j] = r2.randint(7, 9)
                i += 7
            else:
                i += 1
        i = 0
        while i < days:  # crash episodes: 3-5 consecutive flare days, independent of exertion
            if r2.random() < 0.05:
                for j in range(i, min(days, i + r2.randint(3, 5))):
                    episode[j] = True
                i += 6
            else:
                i += 1
    ctx: list[dict] = [{} for _ in range(days)]
    if persona == "pressure_headache":  # separate stream so the other personas' draws are unchanged
        r3 = random.Random(f"{persona}:{seed}:weather")
        p = 1015.0
        for i in range(days):
            step = r3.gauss(0, 2.5) + (r3.uniform(-11, -6) if r3.random() < 0.13 else 0) + (1015.0 - p) * 0.15
            p_new = round(p + step, 1)
            ctx[i] = {"pressure_hpa": p_new, "pressure_change_hpa": round(p_new - p, 1),
                      "temp_max_c": round(r3.gauss(14, 6), 1), "humidity_pct": round(min(100, max(20, r3.gauss(68, 12))))}
            p = p_new
    if persona == "cycle_headache":
        r3 = random.Random(f"{persona}:{seed}:cycle")
        day, length = r3.randint(0, 27), r3.randint(26, 31)
        for i in range(days):
            if day >= length:
                day, length = 0, r3.randint(26, 31)
            if day == 0:
                starts.append((start + dt.timedelta(days=i)).isoformat())
            ctx[i] = {"cycle_phase": cycle_phase(day, length), "cycle_day": day + 1}
            day += 1
    entries: list[Entry] = []
    for i in range(days):
        fatigue = rng.gauss(3.6, 1.0)
        fog = rng.gauss(3.0, 1.0)
        headache = rng.gauss(2.2, 1.0)
        pain = rng.gauss(2.8, 1.0)
        # background random bad days, so even null personas have "flares" to explain
        if rng.random() < 0.09:
            if rng.random() < 0.5:
                fatigue += rng.uniform(3.5, 5)
            else:
                headache += rng.uniform(4.5, 6)
        if episode[i]:
            fatigue += rng.uniform(4, 5)
        if persona == "pem":
            for lag in (1, 2):
                j = i - lag
                if j >= 0 and exertion[j] >= 7 and rng.random() < 0.8:
                    fatigue += rng.uniform(3.5, 4.5)
                    fog += rng.uniform(1, 2)
                    break
        if persona == "sleep_headache" and sleep[i] < 6 and rng.random() < 0.8:
            headache += rng.uniform(5, 6.5)
        if persona == "wine_headache" and i >= 1 and wine[i - 1] and rng.random() < 0.85:
            headache += rng.uniform(5, 6.5)
        if persona == "pressure_headache" and ctx[i]["pressure_change_hpa"] <= -5 and rng.random() < 0.8:
            headache += rng.uniform(5, 6.5)
        if persona == "cycle_headache" and ctx[i]["cycle_phase"] in ("late_luteal", "menstrual") and rng.random() < 0.75:
            headache += rng.uniform(5, 6.5)
        meds = ["multivitamin"] if rng.random() < 0.95 else []
        if persona == "magnesium_effect" and i >= switch:
            meds.append("magnesium")
            fatigue -= 2.0
            fog -= 1.0
        if persona == "vitd_null" and i >= switch:
            meds.append("vitamin d")
        foods = rng.sample(FOODS, k=rng.randint(2, 4))
        if wine[i] and persona != "sparse":
            foods.append("red wine")
        symptoms = {
            "fatigue": _clip(fatigue),
            "brain_fog": _clip(fog),
            "headache": _clip(headache),
            "pain": _clip(pain),
        }
        entries.append(
            Entry(
                date=start + dt.timedelta(days=i),
                symptoms=symptoms,
                sleep_hours=sleep[i],
                exertion=exertion[i],
                foods=foods,
                meds=meds,
                notes=_note(rng, exertion[i], symptoms),
                context=ctx[i],
            )
        )
    # realistic gaps: drop ~8% of days (never the very first day)
    if persona != "sparse":
        entries = [e for k, e in enumerate(entries) if k == 0 or rng.random() > 0.08]
    return entries, {"cycle_starts": starts}


def _scattered(persona: str, seed: int, days: int, start: dt.date) -> tuple[list[Entry], dict]:
    """Occasional symptoms logged as present (no score) or scored, ~88% of days logged."""
    rng = random.Random(f"{persona}:{seed}")
    planted = persona == "scattered"
    # cycles
    lengths = [22, 24, 27, 31, 35, 38] if planted else [27, 28, 28, 29]
    day, length = rng.randint(0, 20), rng.choice(lengths)
    phases, starts = [], []
    for i in range(days):
        if day >= length:
            day, length = 0, rng.choice(lengths)
        if day == 0:
            starts.append((start + dt.timedelta(days=i)).isoformat())
        phases.append(cycle_phase(day, length))
        day += 1
    # recurring mouth-ulcer episodes every 2-4 weeks, 2-4 days long
    episode = [False] * days
    i = rng.randint(3, 20)
    while i < days:
        for j in range(i, min(days, i + rng.randint(2, 4))):
            episode[j] = True
        i += rng.randint(14, 28)
    probiotic_day, biotin_day = int(days * 0.45), int(days * 0.35)
    entries = []
    for i in range(days):
        peri = phases[i] in ("late_luteal", "menstrual")
        sym: dict[str, int] = {}
        unrated: list[str] = []

        def present(name: str, p: float, scored: bool = False) -> None:
            if rng.random() < p:
                if scored:
                    sym[name] = rng.randint(4, 7)
                else:
                    sym[name] = 4
                    unrated.append(name)

        if planted:
            present("back_pain", 0.45 if peri else 0.05)
            present("pelvic_pain", 0.4 if peri else 0.02, scored=True)
            present("period_pain", 0.6 if phases[i] == "menstrual" else 0.0, scored=True)
            near = any(episode[max(0, i - 1):i + 2])
            present("mouth_ulcer", 0.85 if episode[i] else 0.01)
            present("joint_pain", 0.7 if near else 0.03)
            present("low_fever", 0.25 if episode[i] else 0.0)
        else:  # same symptoms, similar overall rates, no structure
            present("back_pain", 0.12)
            present("pelvic_pain", 0.08, scored=True)
            present("period_pain", 0.6 if phases[i] == "menstrual" else 0.0, scored=True)
            present("mouth_ulcer", 0.08)
            present("joint_pain", 0.1)
        # planted: stomach aches become rarer after starting a probiotic; biotin does nothing
        present("stomach_pain", (0.02 if i >= probiotic_day else 0.2) if planted else 0.08, scored=True)
        present("headache", 0.07, scored=True)
        present("poor_sleep", 0.1)
        fatigue = rng.gauss(2.8, 1.0) + (2.5 if planted and episode[i] else 0)
        sym["fatigue"] = _clip(fatigue)
        sleep = round(min(10.0, max(4.0, rng.gauss(7.1, 0.8))) * 2) / 2
        exertion = rng.choice([2, 3, 3, 4, 4, 5, 5, 6, 7])
        meds = (["biotin"] if i >= biotin_day else []) + (["probiotic"] if i >= probiotic_day else [])
        entries.append(Entry(date=start + dt.timedelta(days=i), symptoms=sym, sleep_hours=sleep, exertion=exertion,
                             foods=rng.sample(FOODS, k=rng.randint(2, 4)), meds=meds,
                             notes="" if len(sym) > 1 else "nothing unusual",
                             context={"unrated": unrated} if unrated else {}))
    entries = [e for k, e in enumerate(entries) if k == 0 or rng.random() > 0.12]
    supp = [{"name": "biotin", "started": (start + dt.timedelta(days=biotin_day)).isoformat()},
            {"name": "probiotic", "started": (start + dt.timedelta(days=probiotic_day)).isoformat()}]
    return entries, {"cycle_starts": starts, "supplements": supp}


def _eczema(persona: str, seed: int, days: int, start: dt.date) -> tuple[list[Entry], dict]:
    """Atopic dermatitis: flares start at random, settle over days. Treatments are used on bad days (confounding by
    indication), and a bad day is usually followed by a better one anyway (regression to the mean)."""
    rng = random.Random(f"{persona}:{seed}")
    works = persona == "eczema"
    x, used_prev = rng.uniform(1, 3), False
    entries = []
    for i in range(days):
        if x < 4 and rng.random() < 0.14:
            x = rng.uniform(6, 9)                      # a new flare
        sev = _clip(x + rng.gauss(0, 0.6))
        p_tac = 0.0 if sev < 4 else min(0.65, 0.25 + 0.08 * (sev - 4))
        tac = rng.random() < p_tac
        moist = rng.random() < (0.55 if sev >= 4 else 0.3)
        sym = {"eczema": sev} if sev > 0 else {}
        if sev >= 4:
            sym["itchy_skin"] = _clip(sev + rng.choice([-1, 0, 0, 1]))
        if rng.random() < 0.15:
            sym["poor_sleep"] = 4 if sev < 6 else 6
        meds = (["tacrolimus"] if tac else []) + (["moisturizer"] if moist else [])
        entries.append(Entry(date=start + dt.timedelta(days=i), symptoms=sym,
                             sleep_hours=round(min(9.5, max(4.5, rng.gauss(7.0 - 0.15 * sev, 0.7))) * 2) / 2,
                             exertion=rng.choice([2, 3, 3, 4, 4, 5, 6]), foods=rng.sample(FOODS, k=rng.randint(2, 3)),
                             meds=meds, notes="" if sym else "skin calm"))
        # settling: faster on the day of and after tacrolimus, if it works
        fast = works and (tac or used_prev)
        floor = max(0.5, rng.gauss(1.6, 0.5))
        x = max(floor, x - (rng.uniform(1.6, 2.4) if fast else rng.uniform(0.3, 0.9)))
        used_prev = tac
    entries = [e for k, e in enumerate(entries) if k == 0 or rng.random() > 0.12]
    return entries, {"cycle_starts": [], "supplements": []}


def generate_ending(persona: str, seed: int, end: dt.date, days: int = 70) -> tuple[list[Entry], dict]:
    """Same diary as generate_with_meta(), shifted so the last generated day is `end` (the demo ends today)."""
    n = 9 if persona == "sparse" else SCATTERED_DAYS if persona in ("scattered", "scattered_null") and days == 70 \
        else ECZEMA_DAYS if persona in ("eczema", "eczema_null") and days == 70 else days
    return generate_with_meta(persona, seed, days=days, start=end - dt.timedelta(days=n - 1))


def _note(rng: random.Random, exertion: int, s: dict[str, int]) -> str:
    if max(s.values()) >= 7:
        return rng.choice(["rough day, mostly in bed", "crashed hard", "bad day", "could barely function"])
    if exertion >= 7:
        return rng.choice(["busy day, lots of walking", "did a long errand run", "cleaned the whole flat"])
    return rng.choice(["", "ok day", "quiet day at home", "felt about average"])
