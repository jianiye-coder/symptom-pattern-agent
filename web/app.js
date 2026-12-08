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
const localISO = (d = new Date()) => new Date(d.getTime() - d.getTimezoneOffset() * 6e4).toISOString().slice(0, 10);
const TODAY = localISO();

const S = { me: null, profile: {}, history: [], highlight: null, flagged: new Map(), editing: null, insights: null, dirty: true };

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
const day = (iso, opts) => new Date(iso + "T12:00:00").toLocaleDateString("en-GB", opts);
const AGENTS = { intake: "Intake", pattern: "Pattern", longitudinal: "Long-term view", research: "Research", root_cause: "Possible drivers", protocol: "Plan", preventive: "Review & outlook", safety: "Safety", orchestrator: "Orchestrator" };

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
    if (/^\s*- /.test(line)) {
      if (!list) { list = []; }
      list.push(`<li>${cite(line.replace(/^\s*- /, ""))}</li>`);
      continue;
    }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${cite(line)}</p>`);
  }
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return out.join("");
}

// ================================================================== boot
async function init() {
  $("#today-label").textContent = day(TODAY, { day: "numeric", month: "long", year: "numeric" });
  $("#log-date").value = TODAY;
  $("#log-date").max = TODAY;
  setLongDate();
  const [me, h, { personas }, prof, { entries }] = await Promise.all([
    api("/api/auth/me"), api("/api/health"), api("/api/personas"), api("/api/profile"), api("/api/entries"),
  ]);
  S.me = me;
  S.profile = prof.profile;
  $("#persona").innerHTML = Object.entries(personas)
    .map(([k, v]) => `<option value="${esc(k)}" title="${esc(v)}">${esc(pretty(k))}</option>`).join("");
  $("#mode").textContent = `Model: ${h.llm}${h.public_demo ? " · public demo, synthetic data only" : ""}`;
  if (!me.signed_in && !entries.length && !localStorage.getItem("spa-own")) await loadPersona("scattered", true);
  if (!entries.length && (me.signed_in || localStorage.getItem("spa-own"))) note("Your diary is empty. Write how today went on the Today tab, or tell me here.");
  syncChrome();
  route();
  await refreshToday();
}

function syncChrome() {
  $("#account-btn").textContent = S.me.signed_in ? S.me.email : "Sign in";
  $("#report-link").href = S.me.signed_in ? "/report" : `/report?user=${encodeURIComponent(USER)}`;
  $("#demo-bar").hidden = S.me.signed_in || !S.profile.demo_persona;
  if (S.profile.demo_persona) $("#persona").value = S.profile.demo_persona;
  $("#period-btn").hidden = !S.profile.track_cycle;
}

async function loadPersona(p, quiet = false) {
  const r = await api(`/api/demo/${p}`, { method: "POST" });
  S.profile = (await api("/api/profile")).profile;
  S.history.length = 0;
  S.highlight = null;
  S.editing = null;
  S.dirty = true;
  $("#messages").innerHTML = "";
  if (!quiet) toast(`Opened the synthetic diary “${pretty(p)}”: ${r.loaded} days.`);
  note(`This is a synthetic diary: ${r.description}`);
}

// ================================================================== tabs
function route() {
  const tab = (location.hash || "#today").slice(1);
  const ok = ["today", "overtime", "insights", "plan", "ask"].includes(tab) ? tab : "today";
  $$(".tab").forEach((t) => (t.hidden = t.dataset.tab !== ok));
  $$(".tabs a").forEach((a) => a.classList.toggle("on", a.dataset.tab === ok));
  if (ok === "overtime") renderOverTime();
  if (ok === "insights") renderInsights();
  if (ok === "plan") renderPlan();
}
window.addEventListener("hashchange", route);

// ================================================================== TODAY
function setLongDate() {
  const v = $("#log-date").value;
  $("#long-date").textContent = v ? day(v, { weekday: "long", day: "numeric", month: "long" }) : "";
}

async function refreshToday() {
  const { flags } = await api("/api/flags");
  S.flagged = new Map(flags.map((f) => [f.date, f.note]));
  await Promise.all([renderMemory(), renderChart(), renderLedger(), renderProgress(), renderFollowups(), renderOutlook()]);
}

async function renderOutlook() {
  try {
    const r = await api("/api/review");
    const o = r.data.outlook;
    $("#outlook").innerHTML = o.level === "higher"
      ? `<p class="risk hi"><b>Higher risk than usual.</b></p><ul>${o.reasons.map((x) => `<li>${esc(x.text)}${x.rate_exposed_pct != null ? ` <span class="caption">(a flare followed ${x.rate_exposed_pct}% of such days vs ${x.rate_unexposed_pct}% otherwise)</span>` : ""}</li>`).join("")}</ul><p class="caption">Consider keeping tomorrow lighter.</p>`
      : `<p class="risk">Nothing in your known patterns points to a flare tomorrow.</p><p class="caption">The outlook uses only patterns your own data supports.</p>`;
  } catch { $("#outlook").innerHTML = ""; }
}

async function renderFollowups() {
  const { questions } = await api("/api/questions");
  $("#followups").innerHTML = questions.length
    ? `<h3>A few quick questions</h3>` + questions.map((q) => `
      <form class="fq" data-id="${q.id}"><p>${esc(q.question)} <span class="caption">${esc(day(q.date, { day: "numeric", month: "short" }))}</span></p>
        <div class="row"><input name="a" autocomplete="off" placeholder="Your answer" /><button class="text-btn">Answer</button><button type="button" class="text-btn skip">Skip</button></div></form>`).join("")
    : "";
  $$("#followups .fq").forEach((f) => {
    f.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!f.a.value.trim()) return f.a.focus();
      const r = await api(`/api/questions/${f.dataset.id}`, { method: "POST", body: JSON.stringify({ answer: f.a.value }) });
      toast(r.text);
      S.dirty = true;
      await refreshToday();
    });
    $(".skip", f).addEventListener("click", async () => {
      await api(`/api/questions/${f.dataset.id}`, { method: "DELETE" });
      renderFollowups();
    });
  });
}

async function renderProgress() {
  const p = await api("/api/progress");
  if (p.status !== "ok") {
    $("#progress").innerHTML = `Nothing recorded yet. Patterns usually take 45–60 days of entries to show.`;
    return;
  }
  const max = 150;
  const pos = (d) => `${Math.min(100, (d / max) * 100)}%`;
  const ticks = [30, 60, 90, 120, 150].map((d) => `<i class="tick" style="left:${pos(d)}"><span>${d}d</span></i>`).join("");
  const gap = p.days_since_last_entry;
  const nudge = gap >= 2 && gap <= 30
    ? `<p class="nudge">It's been ${gap} days since your last entry. One line, or “nothing unusual”, keeps the record useful.</p>` : "";
  $("#progress").innerHTML = `<b>Day ${p.span_days}</b> of your record · ${p.n_days} entries (${p.coverage_pct}% of days), longest gap ${p.longest_gap_days} ${p.longest_gap_days === 1 ? "day" : "days"}.
    <div class="ruler" aria-hidden="true"><i class="track"></i><i class="fill" style="width:${pos(p.span_days)}"></i>${ticks}<i class="you" style="left:${pos(p.span_days)}"></i></div>
    Scattered symptoms need months, not weeks: something that comes back every few weeks needs several returns before it can be told apart from chance.${nudge}`;
}

async function renderChart() {
  const q = S.highlight ? `?exposure=${encodeURIComponent(S.highlight)}` : "";
  const d = await api(`/api/chart${q}`);
  const pts = d.points;
  $("#chart-sub").textContent = `red dot = bad day (${d.flare_definition.replace(">=", "at least")})`;
  if (!pts.length) { $("#chart").innerHTML = `<p class="caption">No entries yet.</p>`; return; }
  const W = 760, H = 230, L = 28, R = 6, T = 18, B = 26;
  const t0 = new Date(pts[0].date), t1 = new Date(pts[pts.length - 1].date);
  const span = Math.max(1, (t1 - t0) / 864e5);
  const x = (s) => L + ((new Date(s) - t0) / 864e5 / span) * (W - L - R);
  const y = (v) => T + (1 - v / 10) * (H - T - B);
  const step = (W - L - R) / (span + 1);
  const bw = Math.max(1.2, step * 0.38);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Daily worst symptom severity with flare days and exertion">`;
  for (const g of [0, 5, 10])
    svg += `<line x1="${L}" x2="${W - R}" y1="${y(g)}" y2="${y(g)}" stroke="${g ? "#d6cdbd" : "#1d1c1a"}" ${g ? 'stroke-dasharray="1 3"' : ""}/><text x="${L - 8}" y="${y(g) + 3.5}" font-family="IBM Plex Mono, monospace" font-size="10" fill="#8a8378" text-anchor="end">${g}</text>`;
  for (const p of pts) if (p.exposed) svg += `<rect x="${x(p.date) - step / 2}" y="${T}" width="${step}" height="${y(0) - T}" fill="#f2e3c3"/>`;
  for (const p of pts) if (p.exertion != null) svg += `<rect x="${x(p.date) - bw / 2}" y="${y(p.exertion)}" width="${bw}" height="${y(0) - y(p.exertion)}" fill="${p.exposed ? "#c48a1e" : "#c9c1b3"}"/>`;
  const line = pts.filter((p) => p.severity != null).map((p) => `${x(p.date).toFixed(1)},${y(p.severity).toFixed(1)}`).join(" ");
  svg += `<polyline points="${line}" fill="none" stroke="#1d1c1a" stroke-width="1.5" stroke-linejoin="round"/>`;
  for (const p of pts) if (p.flare) svg += `<circle cx="${x(p.date)}" cy="${y(p.severity)}" r="3.4" fill="#b23a2b" stroke="#f4f0e8" stroke-width="1.5"/>`;
  for (const p of pts) if (S.flagged.has(p.date)) svg += `<line x1="${x(p.date)}" x2="${x(p.date)}" y1="${T - 12}" y2="${y(0)}" stroke="#b23a2b"/><path d="M${x(p.date)},${T - 12} l8,4 l-8,4 z" fill="#b23a2b"/>`;
  let lastMonth = "";
  for (const p of pts) {
    const m = p.date.slice(0, 7);
    if (m !== lastMonth) {
      lastMonth = m;
      svg += `<line x1="${x(p.date)}" x2="${x(p.date)}" y1="${y(0)}" y2="${y(0) + 5}" stroke="#1d1c1a"/><text x="${x(p.date) + 3}" y="${H - 6}" font-family="Public Sans, sans-serif" font-size="10.5" fill="#57524a">${day(p.date, { month: "short", day: "numeric" })}</text>`;
    }
  }
  for (const p of pts)
    svg += `<rect class="hit" data-date="${p.date}" x="${x(p.date) - step / 2}" y="${T - 12}" width="${step}" height="${y(0) - T + 12}" fill="transparent"><title>${day(p.date, { weekday: "short", day: "numeric", month: "short" })} · worst ${p.severity ?? "–"}${p.exertion != null ? ` · exertion ${p.exertion}` : ""}${p.sleep_hours != null ? ` · slept ${p.sleep_hours}h` : ""}\nClick to ${S.flagged.has(p.date) ? "see the note" : "flag for your doctor"}</title></rect>`;
  $("#chart").innerHTML = svg + "</svg>";
  $$("#chart .hit").forEach((r) => r.addEventListener("click", () => openDay(r.dataset.date)));
  $("#legend-exp").hidden = !S.highlight;
  if (S.highlight) $("#legend-exp-label").textContent = d.exposure_label;
}

let ledgerEntries = [];
let ledgerLimit = 21;
async function renderLedger() {
  const [{ entries }, fd] = await Promise.all([api("/api/entries"), api("/api/chart")]);
  const flare = new Map(fd.points.map((p) => [p.date, p.flare]));
  ledgerEntries = entries.slice().reverse();
  const rows = ledgerEntries.slice(0, ledgerLimit).map((e) => {
    const sy = Object.entries(e.symptoms).filter(([, v]) => v > 0);
    const unr = new Set((e.context && e.context.unrated) || []);
    const worst = sy.length ? Math.max(...sy.map(([, v]) => v)) : null;
    const isF = S.flagged.has(e.date);
    const food = [...e.foods.map(esc), ...e.meds.map((m) => `<em>${esc(m)}</em>`)];
    let html = `<tr data-date="${e.date}" class="${flare.get(e.date) ? "flare" : ""} ${isF ? "is-flagged" : ""}">
      <td class="date">${day(e.date, { day: "2-digit", month: "short" })}<small>${day(e.date, { weekday: "short" })}</small></td>
      <td class="num ${worst >= 7 ? "worst-hi" : ""}">${worst ?? "–"}</td>
      <td class="syms">${sy.map(([k, v]) => `${esc(pretty(k))}${unr.has(k) ? "" : " " + v}`).join(", ") || (e.notes ? `<i>${esc(e.notes.slice(0, 40))}</i>` : "–")}</td>
      <td class="num">${e.sleep_hours != null ? e.sleep_hours + "h" : "–"}</td>
      <td class="num">${e.exertion ?? "–"}</td>
      <td class="food">${food.join(", ") || "–"}</td>
      <td class="flag-col"><button class="flag-btn ${isF ? "on" : ""}" data-date="${e.date}" aria-pressed="${isF}" title="${isF ? "Flagged for your doctor" : "Flag for your doctor"}">⚑</button></td></tr>`;
    if (S.editing === e.date)
      html += `<tr class="note-row"><td colspan="7"><form class="flag-editor" data-date="${e.date}">
        <input name="note" value="${esc(S.flagged.get(e.date) || "")}" placeholder="A note for your doctor (optional)" maxlength="300" />
        <button class="text-btn" type="submit">${isF ? "Save" : "Flag day"}</button>
        ${isF ? `<button class="text-btn unflag" type="button">Remove flag</button>` : ""}
        <button class="text-btn cancel" type="button">Cancel</button></form></td></tr>`;
    else if (isF && S.flagged.get(e.date)) html += `<tr class="note-row"><td></td><td colspan="6" class="note">“${esc(S.flagged.get(e.date))}”</td></tr>`;
    return html;
  });
  if (ledgerEntries.length > ledgerLimit) rows.push(`<tr><td colspan="7"><button class="text-btn ledger-more">Show earlier days</button></td></tr>`);
  $("#ledger").innerHTML = rows.join("") || `<tr><td colspan="7" class="caption">No entries yet.</td></tr>`;
  $$("#ledger .flag-btn").forEach((b) => b.addEventListener("click", () => {
    S.editing = S.editing === b.dataset.date ? null : b.dataset.date;
    renderLedger().then(() => $("#ledger .flag-editor input")?.focus());
  }));
  const form = $("#ledger .flag-editor");
  if (form) {
    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      await api("/api/flags", { method: "POST", body: JSON.stringify({ date: form.dataset.date, note: form.note.value }) });
      S.editing = null;
      await refreshToday();
    });
    $(".cancel", form).addEventListener("click", () => { S.editing = null; renderLedger(); });
    $(".unflag", form)?.addEventListener("click", async () => {
      await api(`/api/flags/${form.dataset.date}`, { method: "DELETE" });
      S.editing = null;
      await refreshToday();
    });
  }
  $("#ledger .ledger-more")?.addEventListener("click", () => { ledgerLimit += 30; renderLedger(); });
}

async function openDay(date) {
  if (location.hash && location.hash !== "#today") location.hash = "#today";
  const idx = ledgerEntries.findIndex((e) => e.date === date);
  if (idx < 0) return;
  if (idx >= ledgerLimit) ledgerLimit = idx + 7;
  S.editing = date;
  await renderLedger();
  const row = $(`#ledger tr[data-date="${date}"]`);
  row?.scrollIntoView({ block: "center", behavior: "smooth" });
  row?.classList.add("pulse");
  $("#ledger .flag-editor input")?.focus();
}

async function renderMemory() {
  const { facts, events } = await api("/api/memory");
  $("#facts").innerHTML = facts.length
    ? facts.map((f) => {
        const prov = f.provenance.user_quote ? `You said: “${esc(f.provenance.user_quote.slice(0, 90))}”`
          : f.provenance.tool ? `Inferred from the data (run ${esc(f.provenance.run_id)}). Not confirmed by you.`
          : f.provenance.via === "ui" ? "Added by you." : "";
        return `<li><span class="cat ${f.source}">${esc(pretty(f.category))}</span>${esc(f.statement)}
          <span class="prov">${prov} ${esc(f.created_at.slice(0, 10))}<button class="forget" data-id="${f.id}">forget</button></span></li>`;
      }).join("")
    : `<li class="empty">Nothing yet. Tell it how you define a bad day, or what you've already tried, in Ask.</li>`;
  $("#events").innerHTML = events.slice().reverse().map((e) => `<li>${esc(e.at.slice(0, 16).replace("T", " "))} · #${esc(e.fact_id)} ${esc(e.action)}</li>`).join("");
  $$(".facts .forget").forEach((b) => b.addEventListener("click", async () => {
    await api(`/api/memory/${b.dataset.id}`, { method: "DELETE" });
    renderMemory();
  }));
}

async function logText(text, date) {
  const r = await api("/api/entries", { method: "POST", body: JSON.stringify({ text, date }) });
  S.dirty = true;
  const intake = r.intake || {};
  $("#log-result").innerHTML = (r.care_notice ? `<div class="care">${md(r.care_notice)}</div>` : "") + md((intake.text || "").split("\nA few quick questions:")[0]);
  if (r.extraction && r.extraction.period_started) toast("Recorded a period start.");
  return r;
}

// ================================================================== OVER TIME
async function renderOverTime() {
  const r = await api("/api/longitudinal");
  if (r.status !== "ok") { $("#ot-lede").textContent = "Nothing logged yet."; return; }
  const episodic = r.symptoms.filter((s) => !s.constant);
  const systems = Object.keys(r.systems.by_system).length;
  $("#ot-period").textContent = `${day(r.first_date, { day: "numeric", month: "short", year: "numeric" })} – ${day(r.last_date, { day: "numeric", month: "short", year: "numeric" })}`;
  $("#ot-lede").innerHTML = `Over <b>${r.span_days} days</b> you logged ${r.logged_days} (${r.quiet_days} with nothing notable). <b>${episodic.length} symptoms</b> came and went across <b>${systems} body systems</b>.`;
  $("#ot-discuss").innerHTML = r.attention.length
    ? `<div class="discuss-box"><h3>Worth raising with your doctor</h3><ul>${r.attention.map((a) => `<li><b>${esc(a.title)}.</b> ${esc(a.text)}<br><span class="q">Ask: “${esc(a.question)}”</span></li>`).join("")}</ul><p class="caption">These are patterns in your own record, phrased as questions. They are not a diagnosis.</p></div>`
    : `<p class="caption">Nothing stands out yet. That can change as the record grows.</p>`;
  $("#ot-timeline").innerHTML = r.timeline_svg || "";
  const trend = { more_often: "more often lately", less_often: "less often lately", steady: "steady", not_enough_data: "–" };
  $("#ot-table").innerHTML = `<table class="plain"><thead><tr><th>Symptom</th><th>System</th><th class="num">Days</th><th class="num">Times</th><th>Every</th><th>Trend</th></tr></thead><tbody>${episodic.map((s) => `<tr><td>${esc(s.label)}</td><td class="muted">${esc(s.system_label)}</td><td class="num">${s.days_present}</td><td class="num">${s.episodes}</td><td>${s.typical_gap_days ? `~${s.typical_gap_days} d` : "–"}</td><td>${trend[s.trend] || "–"}</td></tr>`).join("")}</tbody></table>`;
  const pairs = r.cooccurrence.pairs;
  $("#ot-pairs").innerHTML = pairs.length
    ? `<ul class="pairs">${pairs.map((p) => `<li><b>${esc(p.labels[0])}</b> + <b>${esc(p.labels[1])}</b>: within ${r.cooccurrence.window_days} days on ${p.with_b_nearby} of ${p.episodes_a} occasions, against ${p.chance_pct}% on other days</li>`).join("")}</ul>`
    : `<p class="caption">No two symptoms show up together more often than you'd expect by chance.</p>`;
  const c = r.cycle;
  if (c.status === "ok" && c.median_length) {
    const cyc = (c.perimenstrual?.symptoms || []).filter((t) => t.cyclic);
    $("#ot-cycle").innerHTML = `<p>${c.n_starts} period starts logged. Cycles ran <b>${c.shortest}–${c.longest} days</b> (typical ${c.median_length}), <b>${esc(pretty(c.regularity))}</b> by the FIGO definition (variation ${c.variation_days} days; 8 or more counts as irregular).</p>` +
      (cyc.length ? `<p>Around periods: ${cyc.map((t) => `${esc(t.label)} (${t.in_window} of ${t.days_present} days, in ${t.cycles_with_symptom} cycles)`).join("; ")}.</p>` : "");
  } else {
    $("#ot-cycle").innerHTML = `<p class="caption">${esc(c.note || "Turn on cycle tracking in Settings to see this.")}</p>`;
  }
}

// ================================================================== INSIGHTS
const TIER = { 1: "Strong: seen in your own record", 2: "Possible: known from studies, not seen in your record yet", 3: "Weak: worth keeping an eye on" };

async function renderInsights(force = false) {
  if (!S.insights || S.dirty || force) {
    $("#crew").innerHTML = ["pattern", "longitudinal", "research", "root_cause", "protocol", "preventive"].map((a) => `<span class="agent working">${AGENTS[a]}</span>`).join("<i>→</i>");
    $("#insights-body").innerHTML = `<p class="caption">The specialists are reading your notebook…</p>`;
    S.insights = await api("/api/insights");
    S.dirty = false;
  }
  const outs = Object.fromEntries(S.insights.outputs.map((o) => [o.agent, o]));
  $("#crew").innerHTML = S.insights.outputs.map((o) => `<span class="agent" title="${esc(o.writes.join("; ") || "no changes")}">${AGENTS[o.agent]}${o.writes.length ? `<sup>${o.writes.length}</sup>` : ""}</span>`).join("<i>→</i>");
  const hyps = outs.root_cause?.data.hypotheses || [];
  const card = (h) => `<article class="hyp ${h.status}" data-id="${h.id}">
      <h4>${esc(h.title)}</h4><p>${esc(h.statement)}</p>
      ${(h.papers || []).length ? `<p class="papers">${h.papers.map((p) => `<a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.level)}, ${esc(p.year)}</a>`).join(" · ")}</p>` : ""}
      <p class="next">${esc(h.next_step || "")}</p>
      <div class="hyp-actions">${h.status === "confirmed" ? `<span class="tag">You confirmed this</span>` : h.status === "ruled_out" ? `<span class="tag">You ruled this out</span>` : ""}
        <button class="text-btn" data-s="confirmed">Sounds right</button><button class="text-btn" data-s="ruled_out">Not for me</button></div></article>`;
  const disc = hyps.filter((h) => h.kind === "discuss");
  let html = "";
  if (disc.length) html += `<section class="ins"><h3>Worth raising with your doctor</h3><div class="cards">${disc.map(card).join("")}</div></section>`;
  for (const t of [1, 2, 3]) {
    const hs = hyps.filter((h) => h.kind !== "discuss" && h.tier === t && h.status !== "outdated");
    if (hs.length) html += `<section class="ins"><h3>${TIER[t]}</h3><div class="cards">${hs.map(card).join("")}</div></section>`;
  }
  const topics = outs.research?.data.topics || [];
  if (topics.length) html += `<section class="ins"><h3>What studies say</h3>${topics.map((t) => `<div class="topic"><h4>${esc(t.label.charAt(0).toUpperCase() + t.label.slice(1))}</h4><ol class="paperlist">${t.papers.slice(0, 3).map((p) => `<li><span class="lvl">${esc(p.level)}</span> <a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.title)}</a> <span class="caption">${esc(p.venue || "")}, ${esc(p.year)}</span><br><q>${esc(p.key_sentence)}</q></li>`).join("")}</ol></div>`).join("")}<p class="caption">Studies describe groups of people. Every paper here was retrieved from PubMed or Semantic Scholar; none is generated.</p></section>`;
  html += `<details class="ins more"><summary>Statistical details</summary><div class="two-col"><div><h3>Triggers checked in your log</h3>${md(outs.pattern?.text || "")}</div><div><h3>Long-term summary</h3>${md((outs.longitudinal?.text || "").split("\nWorth raising")[0])}</div></div></details>`;
  $("#insights-body").innerHTML = html;
  $$("#insights-body .hyp button").forEach((b) => b.addEventListener("click", async () => {
    const id = b.closest(".hyp").dataset.id;
    await api(`/api/hypotheses/${id}`, { method: "POST", body: JSON.stringify({ status: b.dataset.s }) });
    toast("Saved. The plan and report will use this.");
    renderInsights(true);
  }));
  const { log } = await api("/api/agent-log?limit=40");
  $("#agentlog").innerHTML = log.map((l) => `<li><span class="mono">${esc(l.at.slice(11, 16))}</span> <b>${esc(AGENTS[l.agent] || l.agent)}</b> ${esc(pretty(l.action))} <span class="caption">${esc(l.target)}</span></li>`).join("");
}

// ================================================================== PLAN
const LAYERS = { 1: "Track", 2: "Daily rhythm", 3: "One experiment at a time", 4: "Timing", 5: "With your clinician" };
async function renderPlan() {
  let { plan } = await api("/api/plan");
  if (!plan.length || S.dirty) { await renderInsightsQuiet(); plan = (await api("/api/plan")).plan; }
  const [rev, sup] = await Promise.all([api("/api/review"), api("/api/supplements")]);
  const reviews = rev.data.reviews;
  $("#review").innerHTML = (reviews.length ? `<h3>How it's going</h3><ul class="reviews">${reviews.map((r) => `<li><b>${esc(r.title)}</b> <span class="verdict ${r.verdict}">${esc(pretty(r.verdict))}</span>${r.adherence_pct != null ? ` · followed on ${r.adherence_pct}% of days` : ""}<br>${esc(r.summary)}</li>`).join("")}</ul>` : "")
    + supplementsHTML(sup);
  bindSupplements();
  const visit = plan.find((p) => p.key === "clinician:visit");
  $("#plan-body").innerHTML = Object.entries(LAYERS).map(([n, name]) => {
    const items = plan.filter((p) => String(p.layer) === n && p.status !== "outdated");
    if (!items.length) return "";
    return `<section class="layer"><h3><span class="n">${n}</span> ${name}</h3>${items.map((p) => `
      <article class="pitem ${p.status}" data-id="${p.id}"><div><h4>${esc(p.title)}</h4><p>${esc(p.instruction)}</p><p class="caption">Why: ${esc(p.why)}</p></div>
      <div class="pact">${p.rule && p.rule.type !== "none" ? (p.status === "active" ? `<span class="tag on">Since ${esc(day(p.start_date, { day: "numeric", month: "short" }))}</span><button class="text-btn" data-a="stop">Stop</button>` : `<button class="ink-btn small" data-a="start">Start</button>`) : ""}</div></article>`).join("")}
      ${n === "5" && visit && visit.questions?.length ? `<div class="qs"><h4>Questions to bring</h4><ol>${visit.questions.map((q) => `<li>${esc(q)}</li>`).join("")}</ol><a class="report-link" href="${$("#report-link").href}" target="_blank" rel="noopener">Open visit report ↗</a></div>` : ""}</section>`;
  }).join("");
  $$("#plan-body .pitem button").forEach((b) => b.addEventListener("click", async () => {
    await api(`/api/plan/${b.closest(".pitem").dataset.id}`, { method: "POST", body: JSON.stringify({ action: b.dataset.a }) });
    toast(b.dataset.a === "start" ? "Started. The review will check how it goes." : "Stopped.");
    renderPlan();
  }));
}

function supplementsHTML(sup) {
  const rows = sup.supplements.map((x) => `<li><b>${esc(x.name)}</b> <span class="caption">since ${esc(day(x.started, { day: "numeric", month: "short", year: "numeric" }))}${x.source === "diary" ? " (from your diary)" : ""}</span>
      ${x.source !== "diary" ? `<button class="text-btn rm" data-name="${esc(x.name)}">remove</button>` : ""}<br>${esc(x.summary)}${x.note ? `<div class="supp-note">${esc(x.note)}</div>` : ""}
      ${(x.symptoms || []).filter((s) => s.change !== "no_clear_change").length ? "" : ""}</li>`).join("");
  return `<section class="supps"><h3>What you take, and whether it seems to help</h3>
    <ul class="supplist">${rows || `<li class="caption">Nothing yet. Add a supplement or medication with the date you started it.</li>`}</ul>
    <form id="supp-form" class="row wrap"><input name="name" placeholder="e.g. biotin, probiotic, vitamin D" required maxlength="60" /><label class="caption">started <input type="date" name="started" required max="${TODAY}" /></label><button class="text-btn">Add</button></form>
    <p class="caption">The notebook compares how often each symptom showed up before and since. It needs about two weeks logged on each side and never suggests stopping or changing anything.</p></section>`;
}
function bindSupplements() {
  $("#supp-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target;
    try {
      await api("/api/supplements", { method: "POST", body: JSON.stringify({ name: f.name.value, started: f.started.value }) });
      renderPlan();
    } catch (err) { toast(err.message); }
  });
  $$("#review .rm").forEach((b) => b.addEventListener("click", async () => {
    await api(`/api/supplements/${encodeURIComponent(b.dataset.name)}`, { method: "DELETE" });
    renderPlan();
  }));
}
async function renderInsightsQuiet() { S.insights = await api("/api/insights"); S.dirty = false; }

// ================================================================== ASK
function note(text) {
  const el = document.createElement("div");
  el.className = "qa note";
  el.textContent = text;
  $("#messages").appendChild(el);
}

async function send(text) {
  if (!text.trim()) return;
  const el = document.createElement("article");
  el.className = "qa pending";
  el.innerHTML = `<p class="q">${esc(text)}</p><div class="a">Handing it to the right specialists</div>`;
  $("#messages").appendChild(el);
  el.scrollIntoView({ block: "nearest", behavior: "smooth" });
  try {
    const res = await api("/api/agent", { method: "POST", body: JSON.stringify({ message: text, history: S.history }) });
    el.classList.remove("pending");
    const outs = res.outputs;
    const route = outs.map((o) => AGENTS[o.agent] || o.agent).join(" → ");
    el.querySelector(".a").outerHTML = `<div class="route">${esc(route)}</div>` + outs.map((o) => {
      const d = o.data || {};
      const days = (d.citations || []).slice(0, 8).map((c) => `<span class="day" data-date="${esc(c)}">${esc(c.slice(5))}</span>`).join("");
      const checked = o.agent === "pattern" && d.grounded !== undefined ? `<div class="meta">${days ? `Days used: ${days}<br>` : ""}${d.grounded ? `<span class="ok">Numbers checked against the computation.</span>` : "Some numbers could not be checked."}</div>` : "";
      const writes = o.writes.length ? `<div class="meta">Saved to the notebook: ${esc(o.writes.join("; "))}</div>` : "";
      return `<section class="out ${o.agent}"><h4>${esc(AGENTS[o.agent] || o.agent)}</h4><div class="a">${md(o.text)}</div>${checked}${writes}</section>`;
    }).join("");
    if (outs.some((o) => o.flags.some((f) => f.startsWith("red_flag")))) el.classList.add("alert");
    S.history.push({ role: "user", content: text }, { role: "assistant", content: outs.map((o) => o.text).join("\n").slice(0, 2000) });
    $$(".day", el).forEach((s) => s.addEventListener("click", () => openDay(s.dataset.date)));
    S.dirty = true;
    if (res.route === "log") refreshToday();
  } catch (e) {
    el.classList.remove("pending");
    el.querySelector(".a").textContent = `Something went wrong: ${e.message}`;
  }
}

// ================================================================== settings & account
function toast(msg) {
  let t = $("#toast");
  if (!t) { t = document.createElement("div"); t.id = "toast"; t.setAttribute("role", "status"); document.body.appendChild(t); }
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 3200);
}

async function openSettings() {
  const { profile, cycle_starts } = await api("/api/profile");
  S.profile = profile;
  const f = $("#profile-form");
  f.condition.value = profile.condition || "";
  f.tracked_symptoms.value = (profile.tracked_symptoms || []).join(", ");
  f.city.value = profile.city || "";
  f.track_cycle.checked = !!profile.track_cycle;
  $("#cycle-box").hidden = !profile.track_cycle;
  renderCycleList(cycle_starts);
  $("#profile-msg").textContent = "";
  $("#cycle-date").max = TODAY;
  $("#settings").showModal();
}
function renderCycleList(starts) {
  $("#cycle-list").innerHTML = starts.slice().reverse().slice(0, 12).map((d) => `<li>${esc(day(d, { day: "numeric", month: "short", year: "numeric" }))} <button type="button" data-d="${d}" aria-label="Remove">×</button></li>`).join("") || `<li class="caption">No period starts logged yet.</li>`;
  $$("#cycle-list button").forEach((b) => b.addEventListener("click", async () => {
    const r = await api(`/api/cycle/${b.dataset.d}`, { method: "DELETE" });
    renderCycleList(r.cycle_starts);
    S.dirty = true;
  }));
}

function openAuth(mode) {
  const signup = mode === "signup";
  $("#auth-signed-in").hidden = !S.me.signed_in;
  $("#auth-form").hidden = S.me.signed_in;
  $("#auth-title").textContent = S.me.signed_in ? "Account" : signup ? "Create an account" : "Sign in";
  $("#auth-email").textContent = S.me.email || "";
  $("#auth-submit").textContent = signup ? "Create account" : "Sign in";
  $("#auth-switch").textContent = signup ? "I already have an account" : "Create an account instead";
  $("#auth-form").dataset.mode = signup ? "signup" : "login";
  $("#auth-form").password.autocomplete = signup ? "new-password" : "current-password";
  $("#keep-row").hidden = !signup;
  $("#auth-msg").textContent = !S.me.signup_allowed && signup ? "Accounts are turned off on this public demo, which only holds synthetic diaries. Run your own copy to keep a real diary." : "";
  $("#auth").showModal();
}

// ================================================================== events
$("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); const v = $("#chat-input").value; $("#chat-input").value = ""; send(v); });
$("#suggestions").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") { location.hash = "#ask"; send(e.target.textContent); } });
$("#load").addEventListener("click", async () => { localStorage.removeItem("spa-own"); await loadPersona($("#persona").value); syncChrome(); await refreshToday(); route(); });
$("#start-own").addEventListener("click", async () => {
  if (!confirm("Start an empty diary? The synthetic diary in this browser will be cleared.")) return;
  await api("/api/account", { method: "DELETE" });
  localStorage.setItem("spa-own", "1");
  location.hash = "#today";
  location.reload();
});
$("#log-date").addEventListener("change", setLongDate);
$("#log-btn").addEventListener("click", async () => {
  const text = $("#log-text").value.trim();
  if (!text) return $("#log-text").focus();
  try {
    await logText(text, $("#log-date").value || null);
    $("#log-text").value = "";
    await refreshToday();
  } catch (err) { $("#log-result").textContent = `Couldn't save: ${err.message}`; }
});
$("#quiet-btn").addEventListener("click", async () => {
  const r = await api("/api/quiet", { method: "POST", body: JSON.stringify({ date: $("#log-date").value || TODAY }) });
  toast(r.ok ? "Logged as a quiet day. Thanks, that counts." : r.message);
  S.dirty = true;
  refreshToday();
});
$("#period-btn").addEventListener("click", async () => {
  await api("/api/cycle", { method: "POST", body: JSON.stringify({ date: $("#log-date").value || TODAY }) });
  toast("Period start recorded.");
  S.dirty = true;
});
$("#rerun").addEventListener("click", () => renderInsights(true));
$("#settings-btn").addEventListener("click", openSettings);
$("#account-btn").addEventListener("click", () => openAuth(S.me.signed_in ? "account" : "login"));
$("#auth-switch").addEventListener("click", () => openAuth($("#auth-form").dataset.mode === "signup" ? "login" : "signup"));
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
    $("#profile-msg").textContent = r.note || "Saved.";
    f.city.value = r.profile.city || "";
  } catch (err) { $("#profile-msg").textContent = err.message; }
});
$("#export-link").addEventListener("click", async (e) => {
  e.preventDefault();
  const r = await fetch("/api/export", { headers: { "X-User-Id": USER } });
  const url = URL.createObjectURL(await r.blob());
  Object.assign(document.createElement("a"), { href: url, download: "symptom-notebook-export.json" }).click();
  URL.revokeObjectURL(url);
});
$("#delete-btn").addEventListener("click", async () => {
  if (!confirm(S.me.signed_in ? "Delete your account and everything in it? This can't be undone." : "Delete everything in this browser's diary? This can't be undone.")) return;
  await api("/api/account", { method: "DELETE" });
  location.reload();
});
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

init();
