/* Symptom Notebook front end. Plain JS, no build step. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

// A random id per browser for guests. Signed-in users are identified by an httpOnly cookie instead.
const USER = (() => {
  try {
    let id = localStorage.getItem("spa-user");
    if (!id) {
      id = "v" + crypto.getRandomValues(new Uint32Array(2)).join("").slice(0, 16);
      localStorage.setItem("spa-user", id);
    }
    return id;
  } catch {
    return "demo";
  }
})();
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch {} },
  del: (k) => { try { localStorage.removeItem(k); } catch {} },
};
const localISO = (d = new Date()) => new Date(d.getTime() - d.getTimezoneOffset() * 6e4).toISOString().slice(0, 10);
const TODAY = localISO();
const addDays = (iso, n) => localISO(new Date(new Date(iso + "T12:00:00").getTime() + n * 864e5));

const S = {
  me: null, profile: {}, personas: {}, entries: [], flags: new Map(), chart: null, lon: null,
  insights: null, dirty: true, history: [], date: TODAY,
};

async function api(path, opts = {}) {
  const r = await fetch(path, {
    ...opts,
    headers: { "Content-Type": "application/json", "X-User-Id": USER, "X-Local-Date": TODAY, ...(opts.headers || {}) },
  });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return r.json();
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pretty = (k) => String(k).replace(/_/g, " ");
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const day = (iso, opts) => new Date(iso + "T12:00:00").toLocaleDateString("en-GB", opts);
const shortDay = (iso) => day(iso, { day: "numeric", month: "short" });
const longDay = (iso) => day(iso, { weekday: "long", day: "numeric", month: "long" });
const relDay = (iso) => (iso === TODAY ? "Today" : iso === addDays(TODAY, -1) ? "Yesterday" : day(iso, { weekday: "short", day: "numeric", month: "short" }));
const icon = (id, cls = "") => `<svg class="${cls}"><use href="#i-${id}"/></svg>`;
const AGENTS = { intake: "Intake", pattern: "Pattern", longitudinal: "Long-term view", research: "Research", root_cause: "Possible causes", protocol: "Plan", preventive: "Review", safety: "Safety", orchestrator: "Orchestrator" };
const LABELS = {
  back_pain: "back pain", joint_pain: "joint pain", mouth_ulcer: "mouth ulcer", stomach_pain: "stomach pain",
  itchy_skin: "itchy skin", eczema: "eczema flare", dry_skin: "dry skin", poor_sleep: "poor sleep",
  period_pain: "period pain", pelvic_pain: "pelvic pain", low_fever: "low fever", brain_fog: "brain fog",
};
const label = (k) => LABELS[k] || pretty(k);
const DEFAULT_CHIPS = ["itchy skin", "eczema flare", "headache", "fatigue", "stomach pain", "back pain", "mouth ulcer", "poor sleep"];

// Small markdown: **bold**, "- " lists, paragraphs; [PMID:x] / [S2:x] become links to the paper.
function md(s) {
  const cite = (t) => t
    .replace(/\[PMID:(\d+)\]/g, (_, id) => `<a class="cite" href="https://pubmed.ncbi.nlm.nih.gov/${id}/" target="_blank" rel="noopener">PMID ${id}</a>`)
    .replace(/\[S2:([A-Za-z0-9]+)\]/g, (_, id) => `<a class="cite" href="https://www.semanticscholar.org/paper/${id}" target="_blank" rel="noopener">S2</a>`)
    .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  const out = [];
  let list = null;
  for (const raw of esc(s).split("\n")) {
    const line = raw.trimEnd();
    if (/^\s*- /.test(line)) { (list ||= []).push(`<li>${cite(line.replace(/^\s*- /, ""))}</li>`); continue; }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${cite(line)}</p>`);
  }
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return `<div class="md">${out.join("")}</div>`;
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 3000);
}
const empty = (ico, title, text, action = "") =>
  `<div class="empty"><div class="e-ico">${icon(ico)}</div><h3>${esc(title)}</h3><p>${text}</p>${action}</div>`;
const loading = (text) => `<div class="loading"><div class="spinner"></div><p>${esc(text)}</p></div>`;
const worstOf = (e) => { const v = Object.values(e.symptoms || {}).filter((x) => x > 0); return v.length ? Math.max(...v) : 0; };
const sevClass = (w) => (w >= 7 ? "sev-hi" : w >= 4 ? "sev-mid" : w > 0 ? "sev-low" : "quiet");
const reportHref = () => (S.me?.signed_in ? "/report" : `/report?user=${encodeURIComponent(USER)}`);

// ================================================================== boot
async function init() {
  $("#today-date").textContent = longDay(TODAY);
  $("#log-date").max = TODAY;
  $("#log-date").value = TODAY;
  const [me, h, { personas }, prof, { entries }] = await Promise.all([
    api("/api/auth/me"), api("/api/health"), api("/api/personas"), api("/api/profile"), api("/api/entries"),
  ]);
  S.me = me; S.profile = prof.profile; S.personas = personas; S.entries = entries;
  $("#mode").textContent = h.public_demo ? "Public demo: made-up data only, diaries deleted after 24 hours unused" : `Model: ${h.llm}`;
  const seen = store.get("sn-welcomed") || store.get("spa-own");
  if (!me.signed_in && !entries.length && (!seen || store.get("sn-step"))) showWelcome(store.get("sn-step") === "2" ? 2 : 1);
  syncChrome();
  route();
}

function syncChrome() {
  $$(".account-label").forEach((el) => (el.textContent = S.me.signed_in ? S.me.email : "Sign in"));
  $("#example-banner").hidden = S.me.signed_in || !S.profile.demo_persona;
  $("#period-btn").hidden = !S.profile.track_cycle;
}

// ================================================================== welcome
function showWelcome(step) {
  $("#welcome").hidden = false;
  $$(".welcome-card").forEach((c) => (c.hidden = c.dataset.step !== String(step)));
  document.body.style.overflow = "hidden";
}
function hideWelcome() {
  $("#welcome").hidden = true;
  document.body.style.overflow = "";
  store.set("sn-welcomed", "1");
  store.del("sn-step");
}
$("#w-start").addEventListener("click", () => showWelcome(2));
$("#w-back").addEventListener("click", () => showWelcome(1));
$("#w-example").addEventListener("click", async (e) => {
  e.target.classList.add("busy");
  e.target.textContent = "Opening the example…";
  await loadPersona("scattered");
  hideWelcome();
  location.hash = "#today";
  route();
});
$("#w-done").addEventListener("click", async (e) => {
  const f = $("#w-form");
  e.target.classList.add("busy");
  const body = { track_cycle: f.track_cycle.checked, cycle_applicable: f.track_cycle.checked ? true : undefined };
  if (f.city.value.trim()) body.city = f.city.value.trim();
  try {
    const r = await api("/api/profile", { method: "PUT", body: JSON.stringify(body) });
    S.profile = r.profile;
    if (r.note) toast(r.note);
  } catch (err) { toast(err.message); }
  store.set("spa-own", "1");
  e.target.classList.remove("busy");
  hideWelcome();
  syncChrome();
  location.hash = "#today";
  route();
  setTimeout(() => $("#log-text").focus(), 300);
});

async function loadPersona(p) {
  const r = await api(`/api/demo/${p}`, { method: "POST" });
  S.profile = (await api("/api/profile")).profile;
  S.history.length = 0;
  S.dirty = true;
  S.insights = null;
  resetAsk();
  store.del("spa-own");
  syncChrome();
  toast(`Opened an example diary: ${r.loaded} days of made-up data.`);
}

// ================================================================== routing
const VIEWS = ["today", "patterns", "insights", "plan", "doctor"];
function route() {
  const v = (location.hash || "#today").slice(1);
  const view = VIEWS.includes(v) ? v : "today";
  $$(".view").forEach((s) => (s.hidden = s.dataset.view !== view));
  $$("[data-view]").forEach((a) => a.tagName === "A" && a.classList.toggle("on", a.dataset.view === view));
  window.scrollTo({ top: 0 });
  ({ today: renderToday, patterns: renderPatterns, insights: renderInsights, plan: renderPlan, doctor: renderDoctor })[view]();
}
window.addEventListener("hashchange", route);

async function loadCore() {
  const [{ entries }, chart, { flags }] = await Promise.all([api("/api/entries"), api("/api/chart"), api("/api/flags")]);
  S.entries = entries;
  S.chart = chart;
  S.flags = new Map(flags.map((f) => [f.date, f.note]));
}

// ================================================================== TODAY
async function renderToday() {
  await loadCore();
  renderComposer();
  renderMonth();
  const [prog, lon, qs, rev] = await Promise.all([
    api("/api/progress"), api("/api/longitudinal"), api("/api/questions"), api("/api/review").catch(() => null),
  ]);
  S.lon = lon;
  renderRecord(prog);
  renderHighlights(lon);
  renderFollowup(qs.questions);
  const o = rev?.data?.outlook;
  $("#today-alert").innerHTML = o && o.level === "higher"
    ? `<article class="card alert-card"><span class="a-ico">!</span><div><h3>Tomorrow may be harder than usual</h3><p>${o.reasons.map((x) => esc(x.text)).join(" ")} Consider keeping it lighter.</p></div></article>` : "";
}

function renderComposer() {
  const d = S.date;
  const pill = $(".date-pill");
  $("#date-pill-label").textContent = relDay(d);
  pill.classList.toggle("past", d !== TODAY);
  const existing = S.entries.find((e) => e.date === d);
  $("#composer-q").textContent = existing
    ? (d === TODAY ? "Anything to add for today?" : `Anything to add for ${relDay(d).toLowerCase() === "yesterday" ? "yesterday" : shortDay(d)}?`)
    : (d === TODAY ? "How are you feeling today?" : `How were you on ${longDay(d)}?`);
  $("#period-btn").textContent = d === TODAY ? "My period started today" : `My period started on ${shortDay(d)}`;
  // Quick chips: the person's own frequent symptoms and treatments first, then sensible defaults.
  const counts = {}, meds = {};
  for (const e of S.entries.slice(-90)) {
    for (const [k, v] of Object.entries(e.symptoms || {})) if (v > 0) counts[label(k)] = (counts[label(k)] || 0) + 1;
    for (const m of e.meds || []) meds[m] = (meds[m] || 0) + 1;
  }
  const own = Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([k]) => k);
  const syms = [...new Set([...own, ...DEFAULT_CHIPS])].slice(0, 7);
  const tx = Object.entries(meds).sort((a, b) => b[1] - a[1]).map(([k]) => `used ${k}`).slice(0, 3);
  const text = $("#log-text").value.toLowerCase();
  $("#quick-chips").innerHTML = [...syms, ...tx, "slept badly"].filter((v, i, a) => a.indexOf(v) === i)
    .map((c) => `<button type="button" class="chip ${text.includes(c) ? "added" : ""}" data-chip="${esc(c)}"><span class="plus">${text.includes(c) ? "✓" : "+"}</span>${esc(c)}</button>`).join("");
}

$("#quick-chips").addEventListener("click", (e) => {
  const b = e.target.closest(".chip");
  if (!b) return;
  const ta = $("#log-text");
  const c = b.dataset.chip;
  if (ta.value.toLowerCase().includes(c)) {
    ta.value = ta.value.replace(new RegExp(`(,\\s*)?${c.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`, "i"), "").replace(/^,\s*/, "").trim();
  } else {
    ta.value = ta.value.trim() ? `${ta.value.trim().replace(/[.,]$/, "")}, ${c}` : cap(c);
  }
  renderComposer();
  ta.focus();
});
$("#log-text").addEventListener("input", () => {
  clearTimeout(S._chipT);
  S._chipT = setTimeout(renderComposer, 250);
});
$("#log-text").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("#log-btn").click(); });
$("#log-date").addEventListener("change", (e) => { S.date = e.target.value || TODAY; renderComposer(); $("#saved").hidden = true; });

function parsedTags(entry, extraction = {}) {
  const unr = new Set(entry.context?.unrated || extraction.unrated || []);
  const tags = Object.entries(entry.symptoms || {}).filter(([, v]) => v > 0)
    .map(([k, v]) => `<span class="tag sym ${v >= 7 ? "hi" : ""}">${esc(label(k))}${unr.has(k) ? "" : ` <b>${v}</b>`}</span>`);
  if (entry.sleep_hours != null) tags.push(`<span class="tag blue">slept ${entry.sleep_hours}h</span>`);
  for (const m of entry.meds || []) tags.push(`<span class="tag med">${esc(m)}</span>`);
  for (const f of entry.foods || []) tags.push(`<span class="tag gray">${esc(f)}</span>`);
  if (entry.exertion != null && entry.exertion >= 6) tags.push(`<span class="tag gray">busy day</span>`);
  return tags.join("");
}

function showSaved(title, tags, note = "", care = "") {
  const el = $("#saved");
  el.innerHTML = `${care ? `<div class="care">${md(care)}</div>` : ""}
    <div class="saved-head"><span class="check-dot">${icon("check")}</span><h2>${esc(title)}</h2><button class="link-btn" id="saved-close">Done</button></div>
    ${tags ? `<div class="parsed">${tags}</div>` : ""}${note ? `<p class="saved-note">${note}</p>` : ""}`;
  el.hidden = false;
  $("#saved-close").addEventListener("click", () => (el.hidden = true));
}

$("#log-btn").addEventListener("click", async (e) => {
  const ta = $("#log-text");
  const text = ta.value.trim();
  if (!text) { ta.focus(); ta.placeholder = "Write a few words first, or tap a symptom below."; return; }
  const btn = e.currentTarget;
  btn.classList.add("busy"); btn.textContent = "Saving…";
  try {
    const r = await api("/api/entries", { method: "POST", body: JSON.stringify({ text, date: S.date }) });
    S.dirty = true;
    ta.value = "";
    const n = Object.values(r.entry.symptoms || {}).filter((v) => v > 0).length;
    const unr = (r.extraction?.unrated || []).length;
    let note = "";
    if (r.extraction?.period_started) note = "Recorded a period start. ";
    if (unr) note += "Mentions without a number are saved as moderate. Add a number like “itch 7” if you want to be precise.";
    if (!n && !(r.entry.meds || []).length) note += "No symptom words recognised, so it was saved as a note. Try words like “headache” or “itchy skin”.";
    showSaved(`Saved for ${relDay(S.date).toLowerCase() === "today" ? "today" : relDay(S.date)}`, parsedTags(r.entry, r.extraction), note, r.care_notice || "");
    await renderToday();
  } catch (err) { toast(`Couldn't save: ${err.message}`); }
  btn.classList.remove("busy"); btn.textContent = "Save";
});

$("#quiet-btn").addEventListener("click", async () => {
  const r = await api("/api/quiet", { method: "POST", body: JSON.stringify({ date: S.date }) });
  if (!r.ok) return toast(r.message);
  S.dirty = true;
  showSaved(`${relDay(S.date)} marked as nothing unusual`, "", "Quiet days count. They help the notebook tell real patterns from chance.");
  renderToday();
});
$("#period-btn").addEventListener("click", async () => {
  await api("/api/cycle", { method: "POST", body: JSON.stringify({ date: S.date }) });
  S.dirty = true;
  toast(`Period start recorded for ${relDay(S.date).toLowerCase()}.`);
});

function renderMonth() {
  const byDate = new Map(S.entries.map((e) => [e.date, e]));
  const flare = new Map((S.chart?.points || []).map((p) => [p.date, p.flare]));
  let html = "";
  for (let i = 29; i >= 0; i--) {
    const d = addDays(TODAY, -i);
    const e = byDate.get(d);
    const w = e ? worstOf(e) : null;
    const cls = !e ? "none" : flare.get(d) ? "sev-hi" : sevClass(w);
    const h = !e ? 8 : w ? 18 + w * 8.2 : 12;
    const what = !e ? "not logged" : w ? `worst ${w}/10: ${Object.entries(e.symptoms).filter(([, v]) => v > 0).map(([k]) => label(k)).join(", ")}` : "nothing unusual";
    html += `<button class="mday ${d === TODAY ? "today" : ""}" data-date="${d}" aria-label="${esc(longDay(d))}, ${esc(what)}" title="${esc(shortDay(d))}: ${esc(what)}">
      ${S.flags.has(d) ? `<span class="flag">${icon("flag")}</span>` : ""}<span class="bar ${cls}" style="height:${h}%"></span></button>`;
  }
  $("#month").innerHTML = html;
  $("#month").insertAdjacentHTML("afterend", "");
  const axis = $("#month-card .month-axis") || Object.assign(document.createElement("div"), { className: "month-axis" });
  axis.innerHTML = `<span>${esc(shortDay(addDays(TODAY, -29)))}</span><span>${esc(shortDay(addDays(TODAY, -15)))}</span><span>Today</span>`;
  $("#month").after(axis);
  $$("#month .mday").forEach((b) => b.addEventListener("click", () => openDay(b.dataset.date)));
}

function renderRecord(p) {
  if (p.status !== "ok") {
    $("#record").innerHTML = empty("today", "Your record starts today", "Write one line a day. After about two weeks the notebook can start spotting what comes back.");
    return;
  }
  const goal = 60;
  const n = p.n_days;
  const pct = Math.min(1, n / goal);
  const C = 2 * Math.PI * 40;
  let streak = 0;
  const have = new Set(S.entries.map((e) => e.date));
  for (let d = have.has(TODAY) ? TODAY : addDays(TODAY, -1); have.has(d); d = addDays(d, -1)) streak++;
  const msg = n >= goal ? ["Enough to see patterns", "Keep going: longer records make rarer patterns clearer."]
    : n >= 14 ? ["Patterns are starting to show", `About ${goal - n} more days and the notebook can tell most patterns from chance.`]
    : ["Building your record", `Patterns usually start to show after about two weeks. ${14 - n} to go.`];
  const gap = p.days_since_last_entry;
  $("#record").innerHTML = `<div class="ring-wrap">
      <div class="ring"><svg viewBox="0 0 100 100"><circle class="track" cx="50" cy="50" r="40"/><circle class="val" cx="50" cy="50" r="40" stroke-dasharray="${C}" stroke-dashoffset="${C * (1 - pct)}"/></svg>
        <div class="ring-n"><div>${n}<small>days</small></div></div></div>
      <div class="ring-text"><b>${msg[0]}</b><p>${msg[1]}</p></div></div>
    <div class="stats"><div><b>${p.coverage_pct}%</b>of days logged</div><div><b>${streak}</b>day streak</div><div><b>${p.span_days}</b>days since first entry</div></div>
    ${gap >= 2 && gap <= 30 ? `<p class="hint" style="margin-top:12px">It's been ${gap} days since your last entry. One line, or “Nothing unusual”, keeps the record useful.</p>` : ""}`;
}

function renderHighlights(lon) {
  const items = lon.status === "ok" ? lon.attention : [];
  const colors = ["red", "orange", "purple", "blue"];
  if (!items.length) {
    const n = lon.logged_days || 0;
    $("#highlights").innerHTML = n < 14
      ? empty("patterns", "Nothing to show yet", "When something keeps coming back, shows up together, or follows your cycle, it will appear here.")
      : empty("check", "Nothing stands out", "No pattern in your record is strong enough to flag right now. That can change as it grows.");
    return;
  }
  $("#highlights").innerHTML = `<div class="rows">${items.slice(0, 4).map((a, i) => `
    <a href="#patterns"><span class="dot-ico ${colors[i % 4]}">${i + 1}</span><span class="r-main"><span class="r-title">${esc(a.title)}</span><span class="r-sub clamp">${esc(firstSentence(a.text))}</span></span>${icon("chev", "chev")}</a>`).join("")}</div>`;
}
const firstSentence = (t) => { const m = String(t).match(/^.*?[.!?](\s|$)/); return (m ? m[0] : t).trim(); };

function renderFollowup(questions) {
  const q = questions[0];
  if (!q) { $("#followups").innerHTML = ""; return; }
  $("#followups").innerHTML = `<article class="card ask-card"><p class="eyebrow">Quick question · ${esc(shortDay(q.date))}</p>
    <p class="q-text">${esc(q.question)}</p>
    <form data-id="${q.id}"><input name="a" autocomplete="off" placeholder="Your answer" aria-label="Your answer" /><button class="btn primary small">Answer</button><button type="button" class="btn plain small skip">Skip</button></form>
    ${questions.length > 1 ? `<p class="hint" style="margin-top:8px">${questions.length - 1} more after this.</p>` : ""}</article>`;
  const f = $("#followups form");
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!f.a.value.trim()) return f.a.focus();
    const r = await api(`/api/questions/${f.dataset.id}`, { method: "POST", body: JSON.stringify({ answer: f.a.value }) });
    toast(firstSentence(r.text || "Thanks, saved."));
    S.dirty = true;
    renderToday();
  });
  $(".skip", f).addEventListener("click", async () => {
    await api(`/api/questions/${f.dataset.id}`, { method: "DELETE" });
    renderFollowup(questions.slice(1));
  });
}

// ================================================================== day sheet
async function openDay(date) {
  if (!S.entries.length && !S.chart) await loadCore();
  const e = S.entries.find((x) => x.date === date);
  const note = S.flags.get(date);
  const flagged = S.flags.has(date);
  $("#ds-title").textContent = longDay(date);
  const w = e ? worstOf(e) : 0;
  let html = "";
  if (e) {
    html += `<div class="ds-section"><div class="ds-kv"><div><b>${w ? `${w}/10` : "–"}</b>worst symptom</div><div><b>${e.sleep_hours != null ? e.sleep_hours + "h" : "–"}</b>sleep</div><div><b>${e.exertion ?? "–"}</b>exertion</div></div></div>`;
    const tags = parsedTags(e);
    html += `<div class="ds-section"><h3>${w ? "What you logged" : "Nothing unusual"}</h3>${tags ? `<div class="parsed">${tags}</div>` : `<p class="hint">No symptoms that day.</p>`}${e.notes && e.notes !== "nothing unusual" ? `<p class="ds-note" style="margin-top:10px">“${esc(e.notes)}”</p>` : ""}</div>`;
  } else {
    html += `<div class="ds-section"><h3>Not logged</h3><p class="hint">Unlogged days count as unknown, not as symptom-free. If you remember, add it now.</p></div>`;
  }
  html += `<div class="ds-section"><h3>${e ? "Add to this day" : "Log this day"}</h3>
    <textarea id="ds-text" rows="2" placeholder="e.g. itchy at night, used moisturizer"></textarea>
    <div class="row">${e && w ? "" : `<button class="btn secondary small" id="ds-quiet">Nothing unusual</button>`}<button class="btn primary small" id="ds-save">Save</button></div></div>`;
  html += `<div class="ds-section"><h3>For your doctor</h3>
    ${flagged ? `<p style="margin-bottom:8px"><span class="tag red">${icon("flag")} Flagged</span></p>` : `<p class="hint" style="margin-bottom:8px">Flag a day you want to mention at your next appointment.</p>`}
    <input type="text" id="ds-flag-note" maxlength="300" placeholder="A note for your doctor (optional)" value="${esc(note || "")}" />
    <div class="row">${flagged ? `<button class="btn plain small" id="ds-unflag">Remove flag</button>` : ""}<button class="btn ${flagged ? "secondary" : "primary"} small" id="ds-flag">${flagged ? "Save note" : "Flag this day"}</button></div></div>`;
  if (e) html += `<div class="ds-danger"><button class="link-btn" id="ds-del">Delete this entry</button></div>`;
  $("#ds-body").innerHTML = html;
  const sheet = $("#day-sheet");
  const done = async (msg) => { sheet.close(); toast(msg); S.dirty = true; await refreshCurrent(); };
  $("#ds-save").addEventListener("click", async () => {
    const t = $("#ds-text").value.trim();
    if (!t) return $("#ds-text").focus();
    await api("/api/entries", { method: "POST", body: JSON.stringify({ text: t, date }) });
    done(`Saved for ${shortDay(date)}.`);
  });
  $("#ds-quiet")?.addEventListener("click", async () => {
    const r = await api("/api/quiet", { method: "POST", body: JSON.stringify({ date }) });
    r.ok ? done(`${shortDay(date)} marked as nothing unusual.`) : toast(r.message);
  });
  $("#ds-flag").addEventListener("click", async () => {
    await api("/api/flags", { method: "POST", body: JSON.stringify({ date, note: $("#ds-flag-note").value }) });
    done(flagged ? "Note saved." : "Flagged for your doctor. It will appear in your visit report.");
  });
  $("#ds-unflag")?.addEventListener("click", async () => { await api(`/api/flags/${date}`, { method: "DELETE" }); done("Flag removed."); });
  $("#ds-del")?.addEventListener("click", async () => {
    if (!confirm(`Delete everything logged on ${longDay(date)}?`)) return;
    await api(`/api/entries/${date}`, { method: "DELETE" });
    done("Entry deleted.");
  });
  if (!sheet.open) sheet.showModal();
}
function refreshCurrent() { return route(); }

// ================================================================== PATTERNS
async function renderPatterns() {
  const body = $("#pt-body");
  if (!S.lon || S.dirty) body.innerHTML = loading("Reading your record…");
  const [r] = await Promise.all([api("/api/longitudinal"), S.entries.length ? null : loadCore()]);
  S.lon = r;
  if (r.status !== "ok" || r.logged_days < 7) {
    $("#pt-range").textContent = "";
    body.innerHTML = `<article class="card">${empty("patterns", "Not enough days yet",
      `Patterns need a few weeks of entries. You have ${r.logged_days || 0} logged ${r.logged_days === 1 ? "day" : "days"}. Even “Nothing unusual” days help.`,
      `<a class="btn primary" href="#today">Log today</a>`)}</article>`;
    return;
  }
  const episodic = r.symptoms.filter((s) => !s.constant).sort((a, b) => b.days_present - a.days_present);
  const systems = Object.keys(r.systems.by_system).length;
  $("#pt-range").textContent = `${day(r.first_date, { day: "numeric", month: "short", year: "numeric" })} – ${day(r.last_date, { day: "numeric", month: "short", year: "numeric" })}`;
  let html = `<article class="card"><p class="summary-line">Over <b>${r.span_days} days</b> you logged <b>${r.logged_days}</b>. <b>${episodic.length} ${episodic.length === 1 ? "symptom" : "symptoms"}</b> came and went across <b>${systems} ${systems === 1 ? "part" : "parts"} of the body</b>.</p></article>`;

  if (r.attention.length) {
    html += `<h2 class="section-title">Worth raising with your doctor<small>Patterns in your own record, phrased as questions. Not a diagnosis.</small></h2>
      <ul class="discuss">${r.attention.map((a, i) => `<li><span class="dot-ico ${["red", "orange", "purple", "blue"][i % 4]}">${i + 1}</span><div><h3>${esc(a.title)}</h3><p>${esc(a.text)}</p><div class="ask-q"><span>You could ask</span>“${esc(a.question)}”</div></div></li>`).join("")}</ul>`;
  }

  html += `<h2 class="section-title">Timeline<small>Every symptom you logged, grouped by part of the body.</small></h2>
    <article class="card timeline-card"><div class="tl-scroll">${r.timeline_svg || ""}</div>
      <div class="tl-legend"><span><i></i>A day the symptom was logged</span>${r.cycle?.starts?.length ? `<span><i class="band"></i>Around a period (2 days before to 3 after)</span>` : ""}<span>Unlogged days are unknown, not symptom-free.</span></div></article>`;

  const maxDays = Math.max(...episodic.map((s) => s.days_present), 1);
  const trend = (t) => (t === "more_often" ? `<span class="trend-up">↑ more often lately</span>` : t === "less_often" ? `<span class="trend-down">↓ less often lately</span>` : "");
  const pairs = r.cooccurrence.pairs;
  const c = r.cycle;
  const cyc = c.status === "ok" && c.median_length;
  html += `<div class="grid-2" style="margin-top:18px">
    <article class="card"><div class="card-head"><h2>Most frequent</h2></div><div class="rows">${episodic.map((s) => `
      <div><span class="r-main"><span class="r-title">${esc(cap(s.label))}</span><span class="r-sub">${esc(s.system_label)} · ${s.episodes} ${s.episodes === 1 ? "time" : "times"}${s.typical_gap_days ? `, about every ${s.typical_gap_days} days` : ""} ${trend(s.trend)}</span>
        <div class="freq-bar"><i style="width:${(s.days_present / maxDays) * 100}%"></i></div></span><span class="r-val">${s.days_present} days</span></div>`).join("")}</div></article>
    <div>
      <article class="card"><div class="card-head"><h2>Often together</h2></div>${pairs.length
        ? `<div class="rows">${pairs.map((p) => `<div><span class="dot-ico purple">+</span><span class="r-main"><span class="r-title">${esc(cap(p.labels[0]))} and ${esc(p.labels[1])}</span><span class="r-sub">Within ${r.cooccurrence.window_days} days on ${p.with_b_nearby} of ${p.episodes_a} occasions, against ${p.chance_pct}% by chance</span></span></div>`).join("")}</div>`
        : `<p class="hint">No two symptoms show up together more often than chance would explain.</p>`}</article>
      <article class="card"><div class="card-head"><h2>Your cycle</h2></div>${cyc
        ? `<div class="cycle-stats"><div><b>${c.median_length}</b><span>typical length (days)</span></div><div><b>${c.shortest}–${c.longest}</b><span>range (days)</span></div><div><b>${esc(cap(pretty(c.regularity)))}</b><span>variation ${c.variation_days} days</span></div></div>
           ${(c.perimenstrual?.symptoms || []).filter((t) => t.cyclic).length ? `<p class="hint">Around your period: ${(c.perimenstrual.symptoms.filter((t) => t.cyclic)).map((t) => `${esc(t.label)} (${t.in_window} of ${t.days_present} days)`).join(", ")}.</p>` : ""}
           <p class="hint" style="margin-top:6px">A variation of 8 days or more counts as irregular (FIGO). ${c.n_starts} period starts logged.</p>`
        : `<p class="hint">${esc(c.note || "")} ${S.profile.track_cycle ? "Add period start dates in Settings or tap “My period started” on Today." : "Turn on period tracking in Settings to see this."}</p>`}</article>
    </div></div>`;

  html += `<details class="disclosure" style="margin-top:18px"><summary>All entries<small>${S.entries.length} days</small></summary><div class="d-body"><div class="rows" id="all-entries"></div><button class="btn secondary small" id="more-entries" style="margin-top:10px">Show more</button></div></details>`;
  body.innerHTML = html;
  let limit = 30;
  const list = S.entries.slice().reverse();
  const draw = () => {
    $("#all-entries").innerHTML = list.slice(0, limit).map((e) => {
      const w = worstOf(e);
      const syms = Object.entries(e.symptoms).filter(([, v]) => v > 0).map(([k]) => label(k));
      return `<button class="r-link" data-date="${e.date}"><span class="lg ${w ? sevClass(w) : "quiet"}" style="width:10px;height:10px"></span><span class="r-main"><span class="r-title">${esc(day(e.date, { weekday: "short", day: "numeric", month: "short" }))}</span><span class="r-sub">${esc(syms.join(", ") || "Nothing unusual")}${(e.meds || []).length ? ` · ${esc(e.meds.join(", "))}` : ""}</span></span>${S.flags.has(e.date) ? `<span class="tag red">${icon("flag")}</span>` : ""}${icon("chev", "chev")}</button>`;
    }).join("");
    $$("#all-entries .r-link").forEach((b) => b.addEventListener("click", () => openDay(b.dataset.date)));
    $("#more-entries").hidden = limit >= list.length;
  };
  draw();
  $("#more-entries").addEventListener("click", () => { limit += 60; draw(); });
}

// ================================================================== INSIGHTS
const TIER = {
  1: ["Strong", "Seen in your own record", 3],
  2: ["Possible", "Known from studies, not seen in your record yet", 2],
  3: ["Worth watching", "Not enough to go on yet", 1],
};
async function getInsights(force = false) {
  if (!S.insights || S.dirty || force) {
    S.insights = await api("/api/insights");
    S.dirty = false;
  }
  return S.insights;
}
function workingSteps(el) {
  const names = ["Pattern", "Long-term view", "Research", "Possible causes", "Plan", "Review"];
  let i = 0;
  const draw = () => {
    el.innerHTML = `<div class="loading"><div class="spinner"></div><p>The specialists are reading your notebook. The first time can take about 20 seconds.</p>
      <div class="steps">${names.map((n, j) => `<span class="${j < i ? "done" : j === i ? "now" : ""}">${n}</span>`).join("")}</div></div>`;
  };
  draw();
  const t = setInterval(() => { i = Math.min(names.length - 1, i + 1); draw(); }, 2600);
  return () => clearInterval(t);
}
async function renderInsights(force = false) {
  const body = $("#in-body");
  if (S.entries.length === 0) await loadCore();
  if (S.entries.length < 7) {
    body.innerHTML = `<article class="card">${empty("insights", "Insights need a little history", "After about a week of entries, the notebook can suggest what might be behind your symptoms and what studies say.", `<a class="btn primary" href="#today">Log today</a>`)}</article>`;
    return;
  }
  let stop = null;
  if (!S.insights || S.dirty || force) stop = workingSteps(body);
  let ins;
  try { ins = await getInsights(force); } catch (e) { stop?.(); body.innerHTML = `<article class="card">${empty("insights", "Couldn't finish", esc(e.message), `<button class="btn primary" id="in-retry">Try again</button>`)}</article>`; $("#in-retry").onclick = () => renderInsights(true); return; }
  stop?.();
  const outs = Object.fromEntries(ins.outputs.map((o) => [o.agent, o]));
  const hyps = (outs.root_cause?.data.hypotheses || []).filter((h) => h.kind !== "discuss" && h.status !== "outdated");
  const card = (h) => `<article class="hyp ${h.status}" data-id="${h.id}">
      <h3>${esc(h.title)}</h3><p>${esc(h.statement)}</p>
      ${h.next_step ? `<div class="next"><span>Next step</span>${esc(h.next_step)}</div>` : ""}
      ${(h.papers || []).length ? `<div class="papers">${h.papers.map((p) => `<a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.level)}, ${esc(p.year)}</a>`).join("")}</div>` : ""}
      <div class="feedback"><span class="hint">Does this fit?</span><div class="seg" role="group"><button data-s="confirmed" class="${h.status === "confirmed" ? "on" : ""}">Sounds right</button><button data-s="ruled_out" class="${h.status === "ruled_out" ? "on" : ""}">Not for me</button></div></div></article>`;
  const disc = (outs.root_cause?.data.hypotheses || []).filter((h) => h.kind === "discuss");
  let html = disc.length
    ? `<article class="card"><div class="rows"><a href="#doctor"><span class="dot-ico red">${disc.length}</span><span class="r-main"><span class="r-title">${disc.length === 1 ? "1 pattern is" : `${disc.length} patterns are`} worth raising with your doctor</span><span class="r-sub clamp">${esc(disc.map((h) => h.title).join(" · "))}</span></span>${icon("chev", "chev")}</a></div></article>`
    : "";
  for (const t of [1, 2, 3]) {
    const hs = hyps.filter((h) => h.tier === t);
    if (!hs.length) continue;
    const [name, sub, bars] = TIER[t];
    html += `<h2 class="section-title">${name}<small>${sub}</small></h2><div class="hyps">${hs.map(card).join("")}</div>`;
  }
  if (!html) html = `<article class="card">${empty("check", "Nothing to suggest yet", "No likely explanation stands out in your record so far.")}</article>`;
  const topics = outs.research?.data.topics || [];
  if (topics.length) {
    html += `<h2 class="section-title">What studies say<small>Every paper was retrieved from PubMed or Semantic Scholar. Studies describe groups of people, not you.</small></h2>
      <div class="studies">${topics.map((t) => `<details class="disclosure"><summary>${esc(cap(t.label))}<small>${t.papers.length} ${t.papers.length === 1 ? "paper" : "papers"}</small></summary><div class="d-body">${t.papers.slice(0, 4).map((p) => `<div class="paper"><span class="lvl">${esc(p.level)}</span><a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.title)}</a><div class="meta">${esc(p.venue || "")}${p.venue ? ", " : ""}${esc(p.year)}</div>${p.key_sentence ? `<q>${esc(p.key_sentence)}</q>` : ""}</div>`).join("")}</div></details>`).join("")}</div>`;
  }
  const { log } = await api("/api/agent-log?limit=40");
  html += `<h2 class="section-title">Behind the scenes</h2>
    <details class="disclosure"><summary>How the notebook worked this out<small>${ins.outputs.length} specialists</small></summary><div class="d-body">
      <div class="crew">${ins.outputs.map((o) => `<span title="${esc(o.writes.join("; ") || "no changes")}">${esc(AGENTS[o.agent] || o.agent)}${o.writes.length ? `<sup>${o.writes.length}</sup>` : ""}</span>`).join("")}</div>
      <ol class="agentlog">${log.map((l) => `<li><span class="mono">${esc(l.at.slice(11, 16))}</span><b>${esc(AGENTS[l.agent] || l.agent)}</b> ${esc(pretty(l.action))} <span>${esc(l.target)}</span></li>`).join("")}</ol></div></details>
    <details class="disclosure"><summary>Statistical details</summary><div class="d-body two-col"><div><h3>Triggers checked</h3>${md(outs.pattern?.text || "")}</div><div><h3>Long-term summary</h3>${md((outs.longitudinal?.text || "").split("\nWorth raising")[0])}</div></div></details>
    <p style="margin-top:14px"><button class="btn secondary small" id="in-refresh">Run again</button></p>`;
  body.innerHTML = html;
  $$("#in-body .seg button").forEach((b) => b.addEventListener("click", async () => {
    const id = b.closest(".hyp").dataset.id;
    const status = b.classList.contains("on") ? "open" : b.dataset.s;
    await api(`/api/hypotheses/${id}`, { method: "POST", body: JSON.stringify({ status }) });
    toast(status === "open" ? "Cleared." : "Saved. Your plan and visit report will use this.");
    renderInsights(true);
  }));
  $("#in-refresh").addEventListener("click", () => renderInsights(true));
}

// ================================================================== TREATMENTS (plan)
const VERDICT = {
  changes_seen: ["Changes seen", "green"], no_clear_change: ["No clear change", "gray"], confounded: ["Can't separate", "orange"],
  too_early: ["Too early to tell", "blue"], not_enough_before: ["Need more history", "blue"], helping: ["Seems to help", "green"],
  worse: ["Worse since", "red"], not_followed: ["Not followed yet", "gray"],
  seems_to_help: ["Seems to help", "green"], no_clear_difference: ["No clear difference", "gray"],
  worse_after: ["Higher after use", "red"], not_enough: ["Need more days", "blue"], no_target: ["Nothing to compare", "gray"],
};
const verdictTag = (v) => { const [t, c] = VERDICT[v] || [cap(pretty(v || "")), "gray"]; return v ? `<span class="tag ${c}">${esc(t)}</span>` : ""; };
const LAYERS = { 1: "Keep track", 2: "Daily rhythm", 3: "One experiment at a time", 4: "Timing" };

async function renderPlan() {
  const body = $("#pl-body");
  body.innerHTML = loading("Checking what you use…");
  if (!S.entries.length) await loadCore();
  const sup = await api("/api/supplements");
  let html = `<article class="card"><div class="card-head"><h2>What you use</h2></div>
    <p class="card-sub">Creams, medicines and supplements. The notebook compares how often each symptom showed up before you started and since. It needs about two weeks logged on each side.</p>
    ${sup.supplements.length ? sup.supplements.map((x) => `<div class="supp"><span class="dot-ico green">${icon("plan")}</span><div class="s-main">
        <div class="s-top"><b>${esc(x.name)}</b>${verdictTag(x.verdict || x.status)}</div>
        <span class="s-since">Since ${esc(day(x.started, { day: "numeric", month: "short", year: "numeric" }))}${x.stopped ? ` · compared up to ${esc(shortDay(x.stopped))}` : ""}${x.source === "diary" ? " · from your diary" : ""}</span>
        <p>${esc(cap(x.summary))}</p>${x.note ? `<div class="s-note">${esc(x.note)}</div>` : ""}</div>
        ${x.source !== "diary" ? `<button class="link-btn rm" data-name="${esc(x.name)}">Remove</button>` : ""}</div>`).join("")
      : empty("plan", "Nothing added yet", "Add a cream, medicine or supplement with the date you started it. Mentioning it in your diary (“used tacrolimus”) works too.")}
    <form id="supp-form" class="add-row"><input name="name" placeholder="e.g. tacrolimus, moisturizer, probiotic" required maxlength="60" aria-label="Name" /><input type="date" name="started" required max="${TODAY}" aria-label="Date started" /><button class="btn primary small">Add</button></form></article>`;
  const ORDER = ["seems_to_help", "worse_after", "confounded", "no_clear_difference", "not_enough", "too_early"];
  const occ = (sup.as_needed || []).filter((x) => x.verdict !== "no_target")
    .sort((a, b) => ORDER.indexOf(a.verdict) - ORDER.indexOf(b.verdict));
  if (occ.length) {
    const bar = (v, max) => `<i style="width:${Math.min(100, (Math.abs(v) / max) * 100)}%"></i>`;
    html += `<article class="card"><div class="card-head"><h2>Used when needed</h2></div>
      <p class="card-sub">For things you use on bad days, like a cream during a flare. Each bad day when you used it is compared with bad days just as bad when you didn't, two days later.</p>
      ${occ.map((x) => {
        const r = (x.results || []).find((y) => y.status === "ok");
        const max = r ? Math.max(1, Math.abs(r.mean_change_used), Math.abs(r.mean_change_not_used)) : 1;
        const fmt = (v) => (v <= -0.05 ? `${Math.abs(v).toFixed(1)} lower` : v >= 0.05 ? `${v.toFixed(1)} higher` : "no change");
        return `<div class="supp"><span class="dot-ico blue">${icon("plus")}</span><div class="s-main">
          <div class="s-top"><b>${esc(x.name)}</b>${verdictTag(x.verdict)}</div>
          <span class="s-since">Used on ${x.days_used} days (${x.share_pct}% of logged days since you first used it)</span>
          ${r ? `<div class="compare"><p class="cmp-label">${esc(cap(r.label))}, two days after a bad day</p>
            <div class="cmp-row"><span>With ${esc(x.name)}</span><div class="cmp-bar ${r.mean_change_used < 0 ? "down" : "up"}">${bar(r.mean_change_used, max)}</div><b>${fmt(r.mean_change_used)}</b></div>
            <div class="cmp-row"><span>Without</span><div class="cmp-bar muted ${r.mean_change_not_used < 0 ? "down" : "up"}">${bar(r.mean_change_not_used, max)}</div><b>${fmt(r.mean_change_not_used)}</b></div></div>` : ""}
          <p>${esc(x.summary)}</p></div></div>`;
      }).join("")}
      <p class="hint" style="margin-top:10px">Mention what you used in your diary (“used tacrolimus”) on the days you use it. Days without a mention count as not used.</p></article>`;
  }
  body.innerHTML = html + `<div id="pl-more">${loading("Preparing small experiments…")}</div>`;
  bindSupplements();

  if (S.entries.length < 7) { $("#pl-more").innerHTML = ""; return; }
  let { plan } = await api("/api/plan");
  if (!plan.length || S.dirty) { await getInsights(); plan = (await api("/api/plan")).plan; }
  const rev = await api("/api/review");
  const reviews = rev.data.reviews;
  let more = "";
  if (reviews.length) more += `<article class="card"><div class="card-head"><h2>How your experiments are going</h2></div>${reviews.map((r) => `<div class="review-item"><div class="s-top"><b>${esc(r.title)}</b> ${verdictTag(r.verdict)}${r.adherence_pct != null ? ` <span class="hint">followed on ${r.adherence_pct}% of days</span>` : ""}</div><p>${esc(r.summary)}</p></div>`).join("")}</article>`;
  const groups = Object.entries(LAYERS).map(([n, name]) => {
    const items = plan.filter((p) => String(p.layer) === n && p.status !== "outdated");
    if (!items.length) return "";
    return `<p class="layer-label">${name}</p>${items.map((p) => `<div class="exp" data-id="${p.id}"><div class="x-main"><h3>${esc(p.title)}</h3><p>${esc(p.instruction)}</p><p class="why">Why: ${esc(p.why)}</p></div>
      <div class="x-act">${p.rule && p.rule.type !== "none" ? (p.status === "active" ? `<span class="tag green">Since ${esc(shortDay(p.start_date))}</span><button class="btn plain small" data-a="stop">Stop</button>` : `<button class="btn secondary small" data-a="start">Start</button>`) : ""}</div></div>`).join("")}`;
  }).join("");
  if (groups) more += `<article class="card"><div class="card-head"><h2>Small experiments to try</h2></div><p class="card-sub">Change one thing at a time so you can tell what made the difference. The notebook checks how it goes.</p>${groups}</article>`;
  $("#pl-more").innerHTML = more;
  $$("#pl-more .exp button").forEach((b) => b.addEventListener("click", async () => {
    await api(`/api/plan/${b.closest(".exp").dataset.id}`, { method: "POST", body: JSON.stringify({ action: b.dataset.a }) });
    toast(b.dataset.a === "start" ? "Started. The notebook will check how it goes." : "Stopped.");
    renderPlan();
  }));
}
function bindSupplements() {
  $("#supp-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target;
    try {
      await api("/api/supplements", { method: "POST", body: JSON.stringify({ name: f.name.value, started: f.started.value }) });
      toast(`Added ${f.name.value}.`);
      renderPlan();
    } catch (err) { toast(err.message); }
  });
  $$("#pl-body .rm").forEach((b) => b.addEventListener("click", async () => {
    await api(`/api/supplements/${encodeURIComponent(b.dataset.name)}`, { method: "DELETE" });
    renderPlan();
  }));
}

// ================================================================== DOCTOR
async function renderDoctor() {
  const body = $("#dr-body");
  await loadCore();
  const hero = `<article class="card report-hero"><span class="rh-ico">${icon("doc")}</span><div><h2>Your visit report</h2><p>One printable page: what to discuss, a timeline of your symptoms, what you take, and the days you flagged.</p></div>
    <div class="rh-actions"><a class="btn primary" href="${reportHref()}" target="_blank" rel="noopener">Open report</a></div></article>`;
  if (!S.entries.length) {
    body.innerHTML = hero + `<article class="card">${empty("doctor", "Your report fills in as you log", "Start with a line about today. The more days you log, the more useful the report becomes.", `<a class="btn primary" href="#today">Log today</a>`)}</article>`;
    return;
  }
  body.innerHTML = hero + loading("Gathering what to bring…");
  const lon = await api("/api/longitudinal");
  let questions = [];
  if (S.entries.length >= 7) {
    let { plan } = await api("/api/plan");
    if (!plan.length || S.dirty) { await getInsights(); plan = (await api("/api/plan")).plan; }
    questions = plan.find((p) => p.key === "clinician:visit")?.questions || [];
  }
  const att = lon.status === "ok" ? lon.attention : [];
  if (!questions.length) questions = att.map((a) => a.question);
  const flags = [...S.flags.entries()].sort((a, b) => (a[0] < b[0] ? 1 : -1));
  let html = hero;
  html += `<article class="card"><div class="card-head"><h2>Questions to bring</h2></div>${questions.length
    ? `<ol class="qlist">${questions.map((q) => `<li>${esc(q)}</li>`).join("")}</ol><button class="btn secondary small copy-btn" id="copy-q">Copy questions</button>`
    : `<p class="hint">Nothing specific yet. As patterns show up, questions will appear here.</p>`}</article>`;
  html += `<div class="grid-2">
    <article class="card"><div class="card-head"><h2>Worth raising</h2><a href="#patterns" class="see-all">Details${icon("chev")}</a></div>${att.length
      ? `<div class="rows">${att.map((a, i) => `<div><span class="dot-ico ${["red", "orange", "purple", "blue"][i % 4]}">${i + 1}</span><span class="r-main"><span class="r-title">${esc(a.title)}</span></span></div>`).join("")}</div>`
      : `<p class="hint">Nothing in your record stands out yet.</p>`}</article>
    <article class="card"><div class="card-head"><h2>Flagged days</h2></div>${flags.length
      ? `<div class="rows">${flags.map(([d, n]) => `<button class="r-link" data-date="${d}"><span class="dot-ico red">${icon("flag")}</span><span class="r-main"><span class="r-title">${esc(longDay(d))}</span>${n ? `<span class="r-sub">“${esc(n)}”</span>` : ""}</span>${icon("chev", "chev")}</button>`).join("")}</div>`
      : `<p class="hint">None yet. On Today, tap any day in the last 30 days and choose “Flag this day”.</p>`}</article></div>`;
  body.innerHTML = html;
  $$("#dr-body .r-link").forEach((b) => b.addEventListener("click", () => openDay(b.dataset.date)));
  $("#copy-q")?.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(questions.map((q, i) => `${i + 1}. ${q}`).join("\n")); toast("Copied. Paste them into your notes app."); }
    catch { toast("Couldn't copy. Select the text instead."); }
  });
}

// ================================================================== ASK
function openAsk() {
  $("#ask").classList.add("open");
  $("#ask").setAttribute("aria-hidden", "false");
  $("#scrim").hidden = false;
  setTimeout(() => $("#chat-input").focus(), 250);
}
function closeAsk() {
  $("#ask").classList.remove("open");
  $("#ask").setAttribute("aria-hidden", "true");
  $("#scrim").hidden = true;
}
function resetAsk() {
  $$("#messages > :not(#ask-empty)").forEach((n) => n.remove());
  $("#ask-empty").hidden = false;
}
async function send(text) {
  if (!text.trim()) return;
  $("#ask-empty").hidden = true;
  const box = $("#messages");
  box.insertAdjacentHTML("beforeend", `<div class="bubble-q">${esc(text)}</div>`);
  const a = document.createElement("div");
  a.className = "bubble-a";
  a.innerHTML = `<div class="typing"><i></i><i></i><i></i></div>`;
  box.appendChild(a);
  box.scrollTop = box.scrollHeight;
  try {
    const res = await api("/api/agent", { method: "POST", body: JSON.stringify({ message: text, history: S.history }) });
    const outs = res.outputs;
    a.innerHTML = outs.map((o) => {
      const d = o.data || {};
      const days = (d.citations || []).slice(0, 8).map((c) => `<span class="dayref" data-date="${esc(c)}">${esc(shortDay(c))}</span>`).join("");
      const checked = o.agent === "pattern" && d.grounded !== undefined ? `<div class="meta">${days ? `Days used: ${days}<br>` : ""}${d.grounded ? `<span class="ok">✓ Numbers checked against the calculation.</span>` : "Some numbers could not be checked."}</div>` : "";
      const writes = o.writes.length ? `<div class="meta">Saved: ${esc(o.writes.join("; "))}</div>` : "";
      return `<section><div class="who">${esc(AGENTS[o.agent] || o.agent)}</div>${md(o.text)}${checked}${writes}</section>`;
    }).join("");
    if (outs.some((o) => o.flags.some((f) => f.startsWith("red_flag")))) a.classList.add("alert");
    S.history.push({ role: "user", content: text }, { role: "assistant", content: outs.map((o) => o.text).join("\n").slice(0, 2000) });
    $$(".dayref", a).forEach((s) => s.addEventListener("click", () => { closeAsk(); openDay(s.dataset.date); }));
    S.dirty = true;
    if (res.route === "log" && !$('.view[data-view="today"]').hidden) renderToday();
  } catch (e) {
    a.textContent = `Something went wrong: ${e.message}`;
  }
  a.scrollIntoView({ block: "start", behavior: "smooth" });
}
$$("[data-open-ask]").forEach((b) => b.addEventListener("click", openAsk));
$("#ask-close").addEventListener("click", closeAsk);
$("#scrim").addEventListener("click", closeAsk);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("#ask").classList.contains("open")) closeAsk(); });
$("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); const v = $("#chat-input").value; $("#chat-input").value = ""; send(v); });
$("#suggestions").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") send(e.target.textContent); });

// ================================================================== sheets: settings, examples, account
$$("dialog [data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
$$("dialog.sheet").forEach((d) => d.addEventListener("click", (e) => { if (e.target === d) d.close(); }));

async function openSettings() {
  const [{ profile, cycle_starts }, mem] = await Promise.all([api("/api/profile"), api("/api/memory")]);
  S.profile = profile;
  const f = $("#profile-form");
  f.condition.value = profile.condition || "";
  f.tracked_symptoms.value = (profile.tracked_symptoms || []).join(", ");
  f.city.value = profile.city || "";
  f.track_cycle.checked = !!profile.track_cycle;
  $("#cycle-box").hidden = !profile.track_cycle;
  $("#cycle-date").max = TODAY;
  renderCycleList(cycle_starts);
  renderFacts(mem.facts);
  $("#profile-msg").textContent = "";
  $("#settings").showModal();
}
function renderCycleList(starts) {
  $("#cycle-list").innerHTML = starts.slice().reverse().slice(0, 12).map((d) => `<li>${esc(day(d, { day: "numeric", month: "long", year: "numeric" }))}<button type="button" data-d="${d}">Remove</button></li>`).join("") || `<li class="hint">No period starts logged yet.</li>`;
  $$("#cycle-list button").forEach((b) => b.addEventListener("click", async () => {
    const r = await api(`/api/cycle/${b.dataset.d}`, { method: "DELETE" });
    renderCycleList(r.cycle_starts);
    S.dirty = true;
  }));
}
function renderFacts(facts) {
  $("#facts").innerHTML = facts.length ? facts.map((f) => {
    const src = f.provenance.user_quote ? `You said: “${esc(f.provenance.user_quote.slice(0, 80))}”` : f.provenance.tool ? "Worked out from your data, not confirmed by you" : "Added by you";
    return `<li>${esc(f.statement)}<span class="f-src">${src}<button class="forget" data-id="${f.id}">Forget</button></span></li>`;
  }).join("") : `<li class="f-empty">Nothing yet. Tell it things in Ask, like how you define a bad day or what you've already tried.</li>`;
  $$("#facts .forget").forEach((b) => b.addEventListener("click", async () => {
    await api(`/api/memory/${b.dataset.id}`, { method: "DELETE" });
    renderFacts((await api("/api/memory")).facts);
  }));
}
$$("[data-open-settings]").forEach((b) => b.addEventListener("click", openSettings));
$("#profile-form").track_cycle.addEventListener("change", (e) => ($("#cycle-box").hidden = !e.target.checked));
$("#cycle-add").addEventListener("click", async () => {
  const d = $("#cycle-date").value;
  if (!d) return $("#cycle-date").focus();
  const r = await api("/api/cycle", { method: "POST", body: JSON.stringify({ date: d }) });
  renderCycleList(r.cycle_starts);
  S.dirty = true;
});
$("#profile-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target;
  const body = {
    condition: f.condition.value.trim(),
    tracked_symptoms: f.tracked_symptoms.value.split(/[,，、]/).map((s) => s.trim()).filter(Boolean),
    city: f.city.value.trim(),
    track_cycle: f.track_cycle.checked,
    cycle_applicable: f.track_cycle.checked ? true : undefined,
  };
  try {
    const r = await api("/api/profile", { method: "PUT", body: JSON.stringify(body) });
    S.profile = r.profile;
    S.dirty = true;
    syncChrome();
    f.city.value = r.profile.city || "";
    $("#profile-msg").textContent = r.note || "Saved";
    setTimeout(() => $("#settings").close(), 700);
    route();
  } catch (err) { $("#profile-msg").textContent = err.message; }
});
$("#export-btn").addEventListener("click", async () => {
  const r = await fetch("/api/export", { headers: { "X-User-Id": USER } });
  const url = URL.createObjectURL(await r.blob());
  Object.assign(document.createElement("a"), { href: url, download: "symptom-notebook-export.json" }).click();
  URL.revokeObjectURL(url);
});
$("#delete-btn").addEventListener("click", async () => {
  if (!confirm(S.me.signed_in ? "Delete your account and everything in it? This can't be undone." : "Delete everything in this browser's diary? This can't be undone.")) return;
  await api("/api/account", { method: "DELETE" });
  store.del("sn-welcomed"); store.del("spa-own");
  location.hash = "";
  location.reload();
});

function openExamples() {
  $("#example-list").innerHTML = Object.entries(S.personas).map(([k, v]) => `<button class="row-item ex-row ${S.profile.demo_persona === k ? "current" : ""}" data-p="${esc(k)}"><span><b>${esc(cap(pretty(k)))}</b><span class="r-sub">${esc(v)}</span></span>${icon("chev", "chev")}</button>`).join("");
  $$("#example-list .ex-row").forEach((b) => b.addEventListener("click", async () => {
    b.classList.add("busy");
    await loadPersona(b.dataset.p);
    $("#examples").close();
    route();
  }));
  $("#examples").showModal();
}
$("#b-switch").addEventListener("click", openExamples);
$("#b-own").addEventListener("click", async () => {
  if (!confirm("Start your own diary? The example data in this browser will be cleared.")) return;
  await api("/api/account", { method: "DELETE" });
  store.set("sn-step", "2");
  store.del("spa-own");
  location.hash = "#today";
  location.reload();
});

function openAuth(mode) {
  const signup = mode === "signup";
  $("#auth-signed-in").hidden = !S.me.signed_in;
  $("#auth-form").hidden = S.me.signed_in;
  $("#auth-title").textContent = S.me.signed_in ? "Account" : signup ? "Create an account" : "Sign in";
  $("#auth-email").textContent = S.me.email || "";
  $("#auth-submit").textContent = signup ? "Create account" : "Sign in";
  $("#auth-switch").textContent = signup ? "I have an account" : "Create an account";
  $("#auth-form").dataset.mode = signup ? "signup" : "login";
  $("#auth-form").password.autocomplete = signup ? "new-password" : "current-password";
  $("#keep-row").hidden = !signup;
  $("#auth-msg").textContent = !S.me.signup_allowed && signup ? "Accounts are turned off on this public demo, which only holds made-up diaries. Run your own copy to keep a real diary." : "";
  $("#auth").showModal();
}
$$("[data-open-account]").forEach((b) => b.addEventListener("click", () => openAuth(S.me.signed_in ? "account" : "login")));
$("#auth-switch").addEventListener("click", () => openAuth($("#auth-form").dataset.mode === "signup" ? "login" : "signup"));
$("#auth-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target;
  const signup = f.dataset.mode === "signup";
  try {
    await api(`/api/auth/${signup ? "signup" : "login"}`, { method: "POST", body: JSON.stringify({ email: f.email.value, password: f.password.value, keep_guest_data: f.keep.checked }) });
    location.reload();
  } catch (err) { $("#auth-msg").textContent = err.message; }
});
$("#logout-btn").addEventListener("click", async () => { await api("/api/auth/logout", { method: "POST" }); location.reload(); });

init().catch((e) => toast(`Couldn't load: ${e.message}`));
