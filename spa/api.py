"""FastAPI backend + static web UI.  Run:  uvicorn spa.api:app --reload

Identity: a signed-in user is identified by an httpOnly session cookie (spa.auth). Anyone else is a
guest identified by a random id the browser sends as X-User-Id; a guest can sign up and keep their diary.

Public demo (SPA_PUBLIC_DEMO=1): the mock LLM is forced, sign-up is off by default (synthetic diaries
only), inactive guest diaries are purged and requests are rate-limited per IP.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import analysis, as_needed, auth, context, longitudinal, report, safety, supplements, synth
from .agent import Agent, make_llm
from .agents.base import Workspace, flare_def_for, ignored_for
from .agents.orchestrator import Orchestrator
from .extraction import extract_entry
from .memory import MemoryStore
from .models import Entry, FactCategory

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

PUBLIC_DEMO = os.environ.get("SPA_PUBLIC_DEMO", "").lower() in ("1", "true", "yes")
PURGE_HOURS = float(os.environ.get("SPA_PURGE_HOURS", "24"))
RATE_PER_MIN = int(os.environ.get("SPA_RATE_PER_MIN", "120"))
ALLOW_SIGNUP = os.environ.get("SPA_ALLOW_SIGNUP", "0" if PUBLIC_DEMO else "1").lower() in ("1", "true", "yes")
SECURE_COOKIES = os.environ.get("SPA_SECURE_COOKIES", "1" if PUBLIC_DEMO else "0").lower() in ("1", "true", "yes")

app = FastAPI(title="Symptom Notebook", version="0.2.0")
store = MemoryStore(os.environ.get("SPA_DB_PATH", str(ROOT / "data" / "spa.db")))
if PUBLIC_DEMO:
    from .llm import MockLLM

    llm = MockLLM()  # never spend an API key on anonymous traffic
    store.purge_inactive(PURGE_HOURS)
else:
    llm = make_llm()
agent = Agent(store, llm)
orch = Orchestrator(store, llm)

_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()
_last_purge = [time.time()]


def _client_ip(request: Request) -> str:
    return (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]


def _limited(key: str, per_min: int) -> bool:
    now = time.time()
    with _hits_lock:
        q = _hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= per_min:
            return True
        q.append(now)
    return False


@app.middleware("http")
async def guards(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/auth/login") or path.startswith("/api/auth/signup"):
        if _limited("auth:" + _client_ip(request), 10):
            return JSONResponse({"detail": "Too many attempts; wait a minute."}, status_code=429)
    if PUBLIC_DEMO and path.startswith("/api/"):
        if _limited(_client_ip(request), RATE_PER_MIN):
            return JSONResponse({"detail": "Too many requests; slow down a little."}, status_code=429)
        if time.time() - _last_purge[0] > 3600:
            _last_purge[0] = time.time()
            store.purge_inactive(PURGE_HOURS)
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    return resp


_UID_RE = re.compile(r"[^A-Za-z0-9_-]")


def _uid(x_user_id: Optional[str]) -> str:
    uid = _UID_RE.sub("", (x_user_id or "demo").strip())[:64]
    if uid.startswith("u_"):  # account ids can only come from a session cookie
        uid = "g" + uid
    return uid or "demo"


def ident(request: Request) -> tuple[str, bool]:
    """(user id, signed in?). Session cookie wins; otherwise the guest id header."""
    acct = auth.session_user(store, request.cookies.get(auth.COOKIE))
    if acct:
        return acct, True
    return _uid(request.headers.get("x-user-id")), False


def U(request: Request) -> str:  # noqa: N802
    return ident(request)[0]


def _today(request: Request) -> dt.date:
    """The user's local date (the browser sends it), so 'today' isn't the server's UTC day."""
    v = request.headers.get("x-local-date", "")
    try:
        d = dt.date.fromisoformat(v)
        if abs((d - dt.date.today()).days) <= 1:
            return d
    except ValueError:
        pass
    return dt.date.today()


# ----------------------------------------------------------------------------- request models
class LogIn(BaseModel):
    date: Optional[dt.date] = None
    text: Optional[str] = Field(None, max_length=4000)
    entry: Optional[Entry] = None


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[dict[str, Any]] = Field(default_factory=list)
    date: Optional[dt.date] = None


class FlagIn(BaseModel):
    date: dt.date
    note: str = Field("", max_length=300)


class FactIn(BaseModel):
    category: FactCategory
    subject: str = Field(..., min_length=1, max_length=80)
    statement: str = Field(..., min_length=1, max_length=400)
    value: dict[str, Any] = Field(default_factory=dict)


class AuthIn(BaseModel):
    email: str = Field(..., max_length=320)
    password: str = Field(..., max_length=200)
    keep_guest_data: bool = True


class ProfileIn(BaseModel):
    display_name: Optional[str] = Field(None, max_length=60)
    condition: Optional[str] = Field(None, max_length=120)
    tracked_symptoms: Optional[list[str]] = Field(None, max_length=30)
    city: Optional[str] = Field(None, max_length=120)
    track_cycle: Optional[bool] = None
    cycle_applicable: Optional[bool] = None
    language: Optional[Literal["en", "zh"]] = None


class DateIn(BaseModel):
    date: dt.date


class AnswerIn(BaseModel):
    answer: str = Field(..., min_length=1, max_length=1000)


class StatusIn(BaseModel):
    status: Literal["confirmed", "ruled_out", "open"]


class SupplementIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    started: dt.date
    stopped: Optional[dt.date] = None
    dose: Optional[str] = Field(None, max_length=60)


class PlanIn(BaseModel):
    action: Literal["start", "stop", "done", "reset"]


# ----------------------------------------------------------------------------- basics
@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "llm": llm.name, "public_demo": PUBLIC_DEMO}


@app.get("/api/personas")
def personas() -> dict:
    return {"personas": synth.PERSONAS}


DEMO_PROFILES: dict[str, dict] = {
    "scattered": {"condition": "Scattered symptoms, no diagnosis yet", "track_cycle": True, "cycle_applicable": True},
    "scattered_null": {"condition": "Scattered symptoms, no diagnosis yet", "track_cycle": True,
                       "cycle_applicable": True},
    "pem": {"condition": "Long COVID"},
    "cycle_headache": {"condition": "Migraine", "track_cycle": True, "cycle_applicable": True},
    "pressure_headache": {"condition": "Migraine", "city": "synthetic weather"},
    "eczema": {"condition": "Atopic dermatitis"},
    "eczema_null": {"condition": "Atopic dermatitis"},
    "sleep_headache": {"condition": "Migraine"},
    "wine_headache": {"condition": "Migraine"},
}


# The demo opens a diary where each planted pattern shows (detection rates over many diaries are in the README).
DEMO_SEEDS = {"scattered": 3, "eczema": 10}


@app.post("/api/demo/{persona}")
def load_demo(persona: str, request: Request, seed: Optional[int] = None) -> dict:
    seed = DEMO_SEEDS.get(persona, 1) if seed is None else seed
    if persona not in synth.PERSONAS:
        raise HTTPException(404, f"unknown persona; choose from {list(synth.PERSONAS)}")
    uid, signed_in = ident(request)
    if signed_in:
        raise HTTPException(409, "Demo diaries replace all data, so they are only available when signed out.")
    store.clear_user(uid)
    today = _today(request)
    entries, meta = synth.generate_ending(persona, seed, today)
    n = store.add_entries(uid, entries)
    for s in meta.get("cycle_starts", []):
        store.add_cycle_start(uid, s)
    store.update_profile(uid, DEMO_PROFILES.get(persona, {}) | {"demo_persona": persona, "onboarded": True,
                                                                "supplements": meta.get("supplements", [])})
    context.refresh(store, uid, today)
    store.log(uid, "orchestrator", "demo_loaded", persona, {"entries": n})
    return {"loaded": n, "persona": persona, "description": synth.PERSONAS[persona]}


# ----------------------------------------------------------------------------- accounts
def _set_cookie(resp: Response, token: str) -> None:
    resp.set_cookie(auth.COOKIE, token, max_age=auth.SESSION_DAYS * 86400, httponly=True, samesite="lax",
                    secure=SECURE_COOKIES, path="/")


@app.get("/api/auth/me")
def me(request: Request) -> dict:
    uid, signed_in = ident(request)
    u = store.user_by_id(uid) if signed_in else None
    return {"signed_in": signed_in, "email": u["email"] if u else None, "signup_allowed": ALLOW_SIGNUP,
            "public_demo": PUBLIC_DEMO}


@app.post("/api/auth/signup")
def signup(body: AuthIn, request: Request, response: Response) -> dict:
    if not ALLOW_SIGNUP:
        raise HTTPException(403, "Accounts are turned off on this demo server. It only holds synthetic diaries.")
    err = auth.validate(body.email, body.password)
    if err:
        raise HTTPException(422, err)
    uid, signed_in = ident(request)
    try:
        new_uid, token = auth.signup(store, body.email, body.password,
                                     uid if body.keep_guest_data and not signed_in else None)
    except ValueError as e:
        raise HTTPException(409, str(e))
    _set_cookie(response, token)
    store.log(new_uid, "orchestrator", "account_created", "account", {"kept_guest_data": body.keep_guest_data})
    return {"ok": True, "email": body.email.strip().lower()}


@app.post("/api/auth/login")
def login(body: AuthIn, response: Response) -> dict:
    res = auth.login(store, body.email, body.password)
    if res is None:
        raise HTTPException(401, "Email or password is incorrect.")
    _set_cookie(response, res[1])
    return {"ok": True}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response) -> dict:
    tok = request.cookies.get(auth.COOKIE)
    if tok:
        store.delete_session(auth.token_hash(tok))
    response.delete_cookie(auth.COOKIE, path="/")
    return {"ok": True}


@app.delete("/api/account")
def delete_account(request: Request, response: Response) -> dict:
    uid, signed_in = ident(request)
    if signed_in:
        store.delete_account(uid)
        response.delete_cookie(auth.COOKIE, path="/")
    else:
        store.clear_user(uid)
    return {"ok": True, "deleted": "account and all data" if signed_in else "all data in this browser's diary"}


@app.get("/api/export")
def export(request: Request) -> Response:
    data = store.export_user(U(request))
    return Response(json.dumps(data, indent=2, default=str), media_type="application/json",
                    headers={"Content-Disposition": "attachment; filename=symptom-notebook-export.json"})


# ----------------------------------------------------------------------------- profile & cycle
@app.get("/api/profile")
def get_profile(request: Request) -> dict:
    uid = U(request)
    return {"profile": store.profile(uid), "cycle_starts": store.cycle_starts(uid)}


@app.put("/api/profile")
def put_profile(body: ProfileIn, request: Request) -> dict:
    uid = U(request)
    changes = body.model_dump(exclude_none=True)
    note = None
    if "tracked_symptoms" in changes:
        changes["tracked_symptoms"] = [s.strip().lower()[:40] for s in changes["tracked_symptoms"] if s.strip()][:30]
    if "city" in changes:
        city = changes["city"].strip()
        if city:
            g = context.geocode(city)
            if g["status"] != "ok":
                raise HTTPException(422, f"Couldn't find “{city}”. Try the city name only.")
            changes |= {"city": g["label"], "lat": g["lat"], "lon": g["lon"], "timezone": g["timezone"]}
            note = f"Weather will be added for {g['label']}."
        else:
            changes |= {"city": None, "lat": None, "lon": None}
    prof = store.profile(uid) | changes
    prof["onboarded"] = True
    store.update_profile(uid, prof, replace=True)  # replace, so a removed city really disappears
    store.log(uid, "orchestrator", "profile_updated", "profile", {"keys": sorted(changes)})
    return {"profile": store.profile(uid), "note": note}


@app.post("/api/cycle")
def add_cycle(body: DateIn, request: Request) -> dict:
    uid = U(request)
    store.add_cycle_start(uid, body.date.isoformat())
    context.refresh(store, uid, _today(request))
    store.log(uid, "intake", "period_start", body.date.isoformat())
    return {"cycle_starts": store.cycle_starts(uid)}


@app.delete("/api/cycle/{date}")
def remove_cycle(date: dt.date, request: Request) -> dict:
    uid = U(request)
    if not store.remove_cycle_start(uid, date.isoformat()):
        raise HTTPException(404, "no period start logged on that date")
    return {"cycle_starts": store.cycle_starts(uid)}


# ----------------------------------------------------------------------------- logging (intake agent)
@app.post("/api/entries")
def add_entry(body: LogIn, request: Request) -> dict:
    uid = U(request)
    if body.entry is not None:
        entry, meta = body.entry, {"backend": "structured"}
        store.upsert_entry(uid, entry)
        flags = safety.red_flags(entry.notes)
        return {"entry": entry.model_dump(mode="json"), "extraction": meta, "red_flags": flags,
                "care_notice": safety.care_notice(flags) if flags else None}
    if not body.text:
        raise HTTPException(422, "provide text or entry")
    ws = orch.workspace(uid, _today(request))
    if body.date is None:  # keep the old behaviour for API clients: next day after the last entry
        entries = store.get_entries(uid)
        body.date = (entries[-1].date + dt.timedelta(days=1)) if entries and not request.headers.get("x-local-date") \
            else ws.today
    out = orch.intake.log(ws, body.text, body.date)
    meta = out.data["extraction"]
    if meta.get("period_started"):
        store.add_cycle_start(uid, body.date.isoformat())
        context.refresh(store, uid, ws.today)
    flags = out.data["red_flags"]
    return {"entry": out.data["entry"], "extraction": meta, "red_flags": flags,
            "care_notice": safety.care_notice(flags) if flags else None, "intake": out.model_dump(),
            "questions": out.data["questions"]}


@app.post("/api/quiet")
def quiet_day(request: Request, body: Optional[DateIn] = None) -> dict:
    """One tap: 'nothing unusual today'. A logged day with no symptoms is data; a missing day isn't."""
    uid = U(request)
    d = body.date if body else _today(request)
    old = next(iter(store.get_entries(uid, d.isoformat(), d.isoformat())), None)
    if old and any(v >= longitudinal.PRESENT for v in old.symptoms.values()):
        return {"ok": False, "message": "This day already has symptoms logged."}
    store.upsert_entry(uid, old or Entry(date=d, notes="nothing unusual"))
    store.log(uid, "intake", "quiet_day", d.isoformat())
    return {"ok": True, "date": d.isoformat()}


@app.get("/api/entries")
def list_entries(request: Request) -> dict:
    return {"entries": [e.model_dump(mode="json") for e in store.get_entries(U(request))]}


@app.delete("/api/entries/{date}")
def delete_entry(date: dt.date, request: Request) -> dict:
    uid = U(request)
    with store._lock:
        cur = store._conn.execute("DELETE FROM entries WHERE user_id=? AND date=?", (uid, date.isoformat()))
        store._conn.commit()
    if not cur.rowcount:
        raise HTTPException(404, "no entry on that date")
    return {"ok": True}


@app.get("/api/questions")
def questions(request: Request) -> dict:
    return {"questions": store.questions(U(request))[:6]}


@app.post("/api/questions/{qid}")
def answer_question(qid: int, body: AnswerIn, request: Request) -> dict:
    uid = U(request)
    out = orch.intake.answer(orch.workspace(uid, _today(request)), qid, body.answer)
    if "cycle_start" in str(out.data.get("question", {}).get("field")):
        context.refresh(store, uid, _today(request))
    return out.model_dump()


@app.delete("/api/questions/{qid}")
def dismiss_question(qid: int, request: Request) -> dict:
    if store.close_question(U(request), qid, "dismissed") is None:
        raise HTTPException(404, "no such question")
    return {"ok": True}


# ----------------------------------------------------------------------------- agents
@app.post("/api/agent")
def agent_message(body: ChatIn, request: Request) -> dict:
    uid = U(request)
    return orch.handle(uid, body.message, body.history, _today(request), body.date)


@app.post("/api/chat")
def chat(body: ChatIn, request: Request) -> dict:
    res = agent.run(U(request), body.message, body.history)
    return res.model_dump(mode="json")


@app.get("/api/insights")
def insights(request: Request) -> dict:
    return orch.checkup(U(request), _today(request))


@app.get("/api/longitudinal")
def longitudinal_view(request: Request) -> dict:
    uid = U(request)
    ws = Workspace(store, uid, llm, _today(request))
    r = longitudinal.analyze(ws.entries(), store.cycle_starts(uid))
    return r | {"timeline_svg": report.timeline_svg(r)}


@app.get("/api/hypotheses")
def hypotheses(request: Request) -> dict:
    return {"hypotheses": store.hypotheses(U(request))}


@app.post("/api/hypotheses/{hid}")
def set_hypothesis(hid: int, body: StatusIn, request: Request) -> dict:
    uid = U(request)
    status = {"open": "worth_testing"}.get(body.status, body.status)
    h = store.set_hypothesis_status(uid, hid, status)
    if h is None:
        raise HTTPException(404, "no such hypothesis")
    store.log(uid, "root_cause", "user_set_status", h["key"], {"status": status})
    return {"hypothesis": h}


@app.get("/api/plan")
def plan(request: Request) -> dict:
    return {"plan": store.interventions(U(request))}


@app.post("/api/plan/{iid}")
def plan_action(iid: int, body: PlanIn, request: Request) -> dict:
    uid = U(request)
    today = _today(request).isoformat()
    status, extra = {"start": ("active", {"start_date": today}), "stop": ("stopped", {"stop_date": today}),
                     "done": ("done", {"end_date": today}), "reset": ("suggested", {"start_date": None})}[body.action]
    iv = store.set_intervention_status(uid, iid, status, extra)
    if iv is None:
        raise HTTPException(404, "no such plan item")
    store.log(uid, "protocol", f"user_{body.action}", iv["key"])
    return {"item": iv}


@app.get("/api/review")
def review(request: Request) -> dict:
    uid = U(request)
    return orch.preventive.run(orch.workspace(uid, _today(request))).model_dump()


@app.get("/api/supplements")
def get_supplements(request: Request) -> dict:
    uid = U(request)
    ws = Workspace(store, uid, llm, _today(request))
    reg = store.profile(uid).get("supplements", [])
    declared = {r["name"] for r in reg}
    occ = as_needed.analyze(ws.entries())
    occ["as_needed"] = [x for x in occ["as_needed"] if x["name"] not in declared]
    return {"regimen": reg} | supplements.analyze(ws.entries(), reg, ws.today) | occ


@app.post("/api/supplements")
def add_supplement(body: SupplementIn, request: Request) -> dict:
    uid = U(request)
    name = re.sub(r"\s+", " ", body.name.strip().lower())
    from .extraction import ZH_MEDS

    name = ZH_MEDS.get(name, name)
    reg = [r for r in store.profile(uid).get("supplements", []) if r["name"] != name]
    item = {"name": name, "started": body.started.isoformat()}
    if body.stopped:
        item["stopped"] = body.stopped.isoformat()
    if body.dose:
        item["dose"] = body.dose.strip()
    reg.append(item)
    reg.sort(key=lambda r: r["started"])
    store.update_profile(uid, {"supplements": reg})
    store.log(uid, "intake", "supplement_saved", name, item)
    return {"regimen": reg}


@app.delete("/api/supplements/{name}")
def remove_supplement(name: str, request: Request) -> dict:
    uid = U(request)
    reg = store.profile(uid).get("supplements", [])
    new = [r for r in reg if r["name"] != name.lower()]
    if len(new) == len(reg):
        raise HTTPException(404, "not in your list")
    store.update_profile(uid, {"supplements": new})
    return {"regimen": new}


@app.get("/api/agent-log")
def agent_log(request: Request, limit: int = 60) -> dict:
    return {"log": store.agent_log(U(request), min(max(limit, 1), 500))}


# ----------------------------------------------------------------------------- memory, chart, flags
@app.get("/api/memory")
def get_memory(request: Request, include_inactive: bool = False) -> dict:
    uid = U(request)
    return {"facts": [f.model_dump() for f in store.facts(uid, include_inactive=include_inactive)],
            "events": store.events(uid)[-50:]}


@app.post("/api/memory")
def add_fact(body: FactIn, request: Request) -> dict:
    """User edits memory directly from the UI (source=user, provenance=ui)."""
    from .agent import valid_threshold

    if body.subject == "flare_definition" and valid_threshold(body.value.get("threshold")) is None:
        raise HTTPException(422, "flare_definition needs value.threshold as an integer 1-10")
    f = store.remember(U(request), body.category, body.subject, body.statement, "user", {"via": "ui"}, body.value)
    return {"fact": f.model_dump()}


@app.delete("/api/memory/{fact_id}")
def retract_fact(fact_id: int, request: Request) -> dict:
    f = store.retract(U(request), fact_id, "user removed in UI")
    if f is None:
        raise HTTPException(404, "no such active fact")
    return {"fact": f.model_dump()}


@app.get("/api/chart")
def chart(request: Request, exposure: Optional[str] = None) -> dict:
    uid = U(request)
    ws = Workspace(store, uid, llm, _today(request))
    entries = ws.entries()
    fd = ws.flare_def()
    data = analysis.chart_series(entries, fd.get("symptom"), fd)
    data["flare_definition"] = analysis.flare_label(fd)
    if exposure:
        ser = analysis.exposure_series(entries).get(exposure, {})
        for p in data["points"]:
            p["exposed"] = ser.get(dt.date.fromisoformat(p["date"]), False)
        data["exposure"] = exposure
        data["exposure_label"] = analysis.exposure_label(exposure)
    return data


@app.get("/api/flags")
def list_flags(request: Request) -> dict:
    return {"flags": store.flags(U(request))}


@app.post("/api/flags")
def add_flag(body: FlagIn, request: Request) -> dict:
    return {"flag": store.set_flag(U(request), body.date.isoformat(), body.note)}


@app.delete("/api/flags/{date}")
def remove_flag(date: dt.date, request: Request) -> dict:
    if not store.clear_flag(U(request), date.isoformat()):
        raise HTTPException(404, "day is not flagged")
    return {"ok": True}


@app.get("/api/progress")
def progress(request: Request) -> dict:
    return analysis.logging_progress(store.get_entries(U(request)), _today(request))


def _report(uid: str, today: Optional[dt.date] = None) -> dict:
    fd, _ = flare_def_for(store, uid)
    ws = Workspace(store, uid, llm, today)
    visit = next((i for i in store.interventions(uid) if i["key"] == "clinician:visit"), None)
    prof = store.profile(uid)
    supp = supplements.analyze(ws.entries(), prof.get("supplements", []), ws.today)["supplements"]
    declared = {r["name"] for r in prof.get("supplements", [])}
    occ = [x for x in as_needed.analyze(ws.entries())["as_needed"] if x["name"] not in declared]
    return report.build(ws.entries(), store.facts(uid), store.flags(uid), fd, ignored_for(store, uid), today,
                        cycle_starts=store.cycle_starts(uid), hypotheses=store.hypotheses(uid),
                        questions=(visit or {}).get("questions"), profile=prof, supplements=supp,
                        as_needed=occ)


@app.get("/api/report")
def report_json(request: Request) -> dict:
    return _report(U(request), _today(request))


@app.get("/report", response_class=HTMLResponse)
def report_page(request: Request, user: Optional[str] = None) -> str:
    """Printable visit report. Signed-in users come from the cookie; a plain link can't send headers, so a
    guest's id comes from ?user=."""
    acct = auth.session_user(store, request.cookies.get(auth.COOKIE))
    return report.to_html(_report(acct or _uid(user)))


app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/privacy", response_class=HTMLResponse)
def privacy() -> FileResponse:
    return FileResponse(WEB / "privacy.html")
