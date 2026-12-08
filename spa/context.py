"""Day context the user doesn't type: weather and menstrual-cycle phase.

* Weather comes from Open-Meteo (free, no API key). Hourly pressure, temperature and humidity are
  aggregated to one row per local day and cached in the shared store (`context_days`), so each day
  is fetched once. The archive API covers older days; the forecast API covers the last ~3 months
  and the next two days (used for the risk outlook).
* Cycle phase is computed from the period start dates the user logs. No prediction model: the
  phase of a day is read off the cycle it falls in; days after the last logged start use the
  user's median cycle length, and only up to one cycle ahead.

All network calls fail soft: a timeout returns an error status and the analysis runs without weather.
"""
from __future__ import annotations

import datetime as dt
import statistics
from collections import defaultdict
from typing import Any, Optional

import httpx

from .memory import MemoryStore
from .models import Entry

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = "pressure_msl,temperature_2m,relative_humidity_2m"
ARCHIVE_LAG_DAYS = 6  # the archive trails real time by about 5 days
FORECAST_PAST_MAX = 92
TIMEOUT = 15.0

DEFAULT_CYCLE = 28


# ----------------------------------------------------------------------------- cycle
def cycle_phase(day: int, length: int) -> str:
    """Phase for day `day` (0 = first day of the period) of a cycle of `length` days."""
    if day < 0 or day >= length:
        raise ValueError("day outside cycle")
    if day <= 3:
        return "menstrual"
    if day >= length - 2:
        return "late_luteal"
    ovulation = length - 14
    if ovulation - 1 <= day <= ovulation + 1:
        return "ovulatory"
    return "follicular" if day < ovulation else "luteal"


def cycle_phases(starts: list[str], dates: list[dt.date]) -> dict[dt.date, dict[str, Any]]:
    """Map each date to {cycle_phase, cycle_day}. Dates before the first logged start get nothing."""
    ss = sorted({dt.date.fromisoformat(s) for s in starts})
    if not ss:
        return {}
    lengths = [(b - a).days for a, b in zip(ss, ss[1:]) if 20 <= (b - a).days <= 45]
    typical = int(statistics.median(lengths)) if lengths else DEFAULT_CYCLE
    out: dict[dt.date, dict[str, Any]] = {}
    for d in dates:
        prev = [s for s in ss if s <= d]
        if not prev:
            continue
        start = prev[-1]
        nxt = next((s for s in ss if s > d), None)
        length = (nxt - start).days if nxt else typical
        if not 20 <= length <= 45:  # a missed log: treat as unknown rather than invent a long cycle
            continue
        day = (d - start).days
        if day >= length:
            continue
        out[d] = {"cycle_phase": cycle_phase(day, length), "cycle_day": day + 1}
    return out


# ----------------------------------------------------------------------------- weather
def geocode(city: str, client: Optional[httpx.Client] = None) -> dict:
    c = client or httpx.Client(timeout=TIMEOUT)
    try:
        r = c.get(GEO_URL, params={"name": city, "count": 1, "language": "en"})
        r.raise_for_status()
        res = (r.json().get("results") or [])
    except (httpx.HTTPError, ValueError) as e:
        return {"status": "error", "error": f"geocoding failed: {type(e).__name__}"}
    if not res:
        return {"status": "not_found", "query": city}
    g = res[0]
    label = ", ".join(x for x in (g.get("name"), g.get("admin1"), g.get("country")) if x)
    return {"status": "ok", "lat": round(g["latitude"], 3), "lon": round(g["longitude"], 3),
            "timezone": g.get("timezone", "auto"), "label": label}


def daily_from_hourly(hourly: dict) -> dict[str, dict[str, float]]:
    """Aggregate Open-Meteo hourly arrays to one row per local date."""
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for i, t in enumerate(hourly.get("time", [])):
        d = t[:10]
        for key in ("pressure_msl", "temperature_2m", "relative_humidity_2m"):
            v = (hourly.get(key) or [None] * (i + 1))[i]
            if v is not None:
                acc[d][key].append(float(v))
    out: dict[str, dict[str, float]] = {}
    for d, vals in acc.items():
        if len(vals.get("pressure_msl", [])) < 12:  # incomplete day
            continue
        out[d] = {
            "pressure_hpa": round(statistics.fmean(vals["pressure_msl"]), 1),
            "temp_max_c": round(max(vals["temperature_2m"]), 1) if vals.get("temperature_2m") else None,
            "humidity_pct": round(statistics.fmean(vals["relative_humidity_2m"]), 0)
            if vals.get("relative_humidity_2m") else None,
        }
    return out


def with_pressure_change(days: dict[str, dict]) -> dict[str, dict]:
    """Add pressure_change_hpa = today's mean pressure minus yesterday's (only when yesterday is known)."""
    out = {}
    for d in sorted(days):
        row = {k: v for k, v in days[d].items() if v is not None}
        prev = (dt.date.fromisoformat(d) - dt.timedelta(days=1)).isoformat()
        if prev in days and "pressure_hpa" in days[prev] and "pressure_hpa" in row:
            row["pressure_change_hpa"] = round(row["pressure_hpa"] - days[prev]["pressure_hpa"], 1)
        out[d] = row
    return out


def fetch_weather(lat: float, lon: float, start: dt.date, end: dt.date, today: Optional[dt.date] = None,
                  client: Optional[httpx.Client] = None) -> dict:
    """Daily weather for [start - 1 day, end] (the extra day gives the first pressure change)."""
    today = today or dt.date.today()
    c = client or httpx.Client(timeout=TIMEOUT)
    start = start - dt.timedelta(days=1)
    days: dict[str, dict] = {}
    errors: list[str] = []
    base = {"latitude": lat, "longitude": lon, "hourly": HOURLY, "timezone": "auto"}
    arch_end = min(end, today - dt.timedelta(days=ARCHIVE_LAG_DAYS))
    if start <= arch_end:
        try:
            r = c.get(ARCHIVE_URL, params=base | {"start_date": start.isoformat(), "end_date": arch_end.isoformat()})
            r.raise_for_status()
            days.update(daily_from_hourly(r.json().get("hourly", {})))
        except (httpx.HTTPError, ValueError) as e:
            errors.append(f"archive: {type(e).__name__}")
    if end > arch_end or start > arch_end:
        past = min(FORECAST_PAST_MAX, max(1, (today - max(start, arch_end)).days + 1))
        try:
            r = c.get(FORECAST_URL, params=base | {"past_days": past, "forecast_days": 3})
            r.raise_for_status()
            for d, row in daily_from_hourly(r.json().get("hourly", {})).items():
                days.setdefault(d, row)
        except (httpx.HTTPError, ValueError) as e:
            errors.append(f"forecast: {type(e).__name__}")
    return {"status": "ok" if days else "error", "days": with_pressure_change(days), "errors": errors}


# ----------------------------------------------------------------------------- store glue
def refresh(store: MemoryStore, user_id: str, today: Optional[dt.date] = None,
            client: Optional[httpx.Client] = None) -> dict:
    """Fill missing weather days for the user's logged range (+2 forecast days) and recompute cycle phases.
    Returns what was done, for the agent log."""
    today = today or dt.date.today()
    prof = store.profile(user_id)
    entries = store.get_entries(user_id)
    done: dict[str, Any] = {"weather_days_added": 0, "cycle_days": 0}
    if prof.get("lat") is not None and entries:
        have = store.context(user_id)
        want = [entries[0].date + dt.timedelta(days=i) for i in range((today - entries[0].date).days + 3)]
        missing = [d for d in want if "pressure_hpa" not in have.get(d.isoformat(), {})]
        if missing:
            w = fetch_weather(prof["lat"], prof["lon"], missing[0], missing[-1], today, client)
            done["weather_status"] = w["status"]
            if w["errors"]:
                done["weather_errors"] = w["errors"]
            for d, row in w["days"].items():
                if dt.date.fromisoformat(d) >= entries[0].date - dt.timedelta(days=1):
                    store.set_context(user_id, d, row | {"weather_source": "open-meteo"})
                    done["weather_days_added"] += 1
    starts = store.cycle_starts(user_id)
    if starts and entries:
        dates = [entries[0].date + dt.timedelta(days=i) for i in range((today - entries[0].date).days + 3)]
        for d, ph in cycle_phases(starts, dates).items():
            store.set_context(user_id, d.isoformat(), ph)
            done["cycle_days"] += 1
    return done


def enrich(entries: list[Entry], context: dict[str, dict]) -> list[Entry]:
    """Copy stored day context onto entries (entries' own context wins, e.g. synthetic personas)."""
    if not context:
        return entries
    return [e.model_copy(update={"context": context.get(e.date.isoformat(), {}) | e.context}) for e in entries]


def outlook(context: dict[str, dict], today: dt.date) -> dict:
    """Tomorrow's known context (forecast pressure change, cycle phase) for the risk outlook."""
    tmr = (today + dt.timedelta(days=1)).isoformat()
    return {"date": tmr, **context.get(tmr, {})}
