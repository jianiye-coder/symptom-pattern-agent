# symptom-pattern-agent

[![Symptom Notebook, Today screen with an example diary: one box to write how you feel, quick-add chips for common symptoms and treatments, and a 30-day strip coloured by how bad each day was](docs/screenshot.jpg)](https://symptom-notebook.onrender.com)

**Live demo: [symptom-notebook.onrender.com](https://symptom-notebook.onrender.com)** (synthetic diaries only; the first visit after a quiet spell can take a few seconds to wake up)

I built the Symptom-Pattern Agent because I've had atopic dermatitis since childhood, and the only way to know if a treatment helped was to track it myself. It turns daily check-ins into structured data. A team of specialist agents shares one memory and uses statistics to find patterns and to test whether a treatment actually helps. An evaluation harness checks every number and blocks unsafe medical advice.

You write a line about your day in plain words (no scores needed). Over weeks, the notebook finds what keeps coming back, which symptoms show up together, what follows your menstrual cycle, and whether a cream, medicine or supplement you use seems to change anything. It turns that into a one-page report for your doctor, with questions to ask.
Every number is computed by code and checked before you see it; every study it cites is a real paper it retrieved.

More than ten years on, no ointment has cleared my skin for good, so I wrote down what I used and how my skin was, day after day, and compared. Later I realised the same record could hold my other small, scattered symptoms too: recurring cheilitis, blisters on my tongue, stomach aches, back discomfort, and a cycle that doesn't always arrive on time. None of them alone felt worth a doctor's visit, but I wanted to know whether they were connected. My own logs are not in this repo or the demo.

The project has four parts:

* **specialist agents with a shared, persistent memory**: Intake, Pattern, Long-term view, Research, Possible drivers, Plan, and Review & outlook, coordinated by an orchestrator
* a **tool-calling harness** that enforces groundedness, citation checks and safety outside the model
* a **product layer**: accounts, settings, data export and deletion, a printable visit report
* an **offline eval suite** that runs in CI with no API key

> **Not medical advice.** This is a portfolio/demo project. It uses **synthetic data only**; no real health data is included in this repo or the demo.
> It does not diagnose and never recommends starting, stopping or changing medication.
> If you have urgent symptoms, contact emergency services.

## The problem

Some chronic conditions, such as endometriosis, autoimmune disorders and fatigue-related illnesses, can take years to diagnose. One reason is that symptoms show up in scattered pieces:

* a headache on Monday
* bad sleep on Wednesday
* unusual fatigue on Friday
* joint pain the next week
* something similar again a month later

On its own, none of these seems worth a doctor's visit. Over months, they can form a pattern worth investigating. This project organizes those scattered notes into a structured timeline, finds patterns the patient may not have noticed, and puts them into a one-page report a doctor can read (`spa/report.py`).

LLMs alone are a poor fit for this, for three reasons:

* They invent statistics.
* They see patterns in noise.
* They drift into medical advice.

This project tests one design that addresses those failures. The model decides *which* question to ask of the data, and code computes every number. The harness checks the answer before the user sees it.

## The specialists and their shared memory

```mermaid
flowchart LR
    U[Message or diary line] --> O{Orchestrator<br/>rule-based routing}
    O -->|diary line| I[Intake]
    O -->|why / doctor| P[Pattern]
    P --> LT[Long-term view]
    LT --> R[Research<br/>PubMed + Semantic Scholar]
    R --> RC[Possible drivers]
    RC --> PL[Plan]
    PL --> RV[Review & outlook]
    O -->|statistics question| QA[Q&A harness<br/>tool calls + grounding]
    I & P & LT & R & RC & PL & RV & QA <--> M[(Shared memory<br/>entries · facts · cycle · supplements ·<br/>evidence · hypotheses · plan · agent log)]
```

| Agent | What it does | What it writes to shared memory |
|---|---|---|
| **Intake** (`spa/agents/intake.py`) | Turns a free-text day into an entry, in English or Chinese ("腰酸背痛，舌头长泡" works). Separates symptoms from possible triggers. Asks up to three follow-up questions chosen by rules: missing sleep or effort, a bad day ("what was different?"), a supplement seen for the first time, stress without a number, a period mentioned with cycle tracking on. | The entry, follow-up questions, period starts |
| **Pattern** (`spa/agents/pattern.py`) | Adds daily weather (Open-Meteo, from your city) and cycle phase (from period starts), then runs the trigger scan: what comes 0-3 days before a bad day, with multiple-comparison control. | Context per day, scan results in the agent log |
| **Long-term view** (`spa/longitudinal.py`) | The core for scattered symptoms: how often each comes back, which come together, which follow the cycle, cycle regularity by the FIGO definition, which body systems are involved, and what is worth raising with a doctor. | Items worth raising, research topics |
| **Research** (`spa/research.py`) | Searches PubMed (and Semantic Scholar with a key) for the topics the other agents raised, using a curated query per topic. Ranks by evidence level (meta-analysis > trial > review), drops case reports, and keeps only papers whose title matches the topic. | Papers with their real PMIDs |
| **Possible drivers** (`spa/agents/root_cause.py`) | Combines your statistics and the stored papers into three tiers: strong (seen in your record), possible (known from studies, not seen yet, with how to start tracking it), weak (worth watching). Plus "worth raising with your doctor". A status you set ("sounds right" / "not for me") is never overwritten. | Hypotheses with their evidence |
| **Plan** (`spa/agents/protocol.py`) | Five layers: what to track, daily rhythm, one experiment at a time, timing around risky windows, questions for your clinician. Each item has a measurable rule. Never touches medication. | Plan items |
| **Review & outlook** (`spa/agents/preventive.py`) | Checks the items you started: were they followed, did bad days change (bootstrap interval). Gives tomorrow's outlook from patterns your own data supports. Compares symptoms before and since each supplement, and checks treatments used only when needed (a cream on flare days) against similar days without them. Answers "does X help?" about the named treatment. | Outcomes |

Every agent follows one contract (`spa/agents/base.py`): code computes the result and writes it to the store; a real model may then rewrite the text, and the rewrite is kept only if every number is grounded, every citation was actually retrieved, and the safety guard passes. With the mock backend the deterministic text is final, so the whole product works without an API key. Every write is logged with the agent's name, so "How the notebook worked this out" on the Insights tab shows the trail.

### Scattered symptoms: what the long-term view checks

A symptom counts as present on a logged day when it is mentioned (stored as 4/10) or scored 4 or more. Days without an entry are unknown, not symptom-free, which is why there is a one-tap "Nothing unusual today".

* **Recurrence**: episodes (runs of days), typical gap, and whether it became more or less frequent (first vs. second half, Fisher test).
* **Together**: does symptom B appear within 2 days of A's episodes more often than on days away from A? Overlapping episodes count once and comparison days are spaced out, so neighbouring days don't count twice. Fisher exact test, Benjamini-Hochberg across pairs. (An earlier version used a binomial test against B's rate on all days away from A; it was biased by logging gaps and found false pairs in a quarter of null diaries, so it was replaced.)
* **Cycle**: for each symptom, the share of its days in the window from 2 days before to 3 days after a period starts, against that window's share of logged days. It must also show up in at least 3 different cycles, so one cluster in one cycle doesn't count.
* **Supplements** (`spa/supplements.py`): symptom frequency before vs. since starting. It needs 14 logged days on each side. If another supplement started in between, the comparison window ends the day before it, or the result is marked as overlapping and not credited to either. Biotin gets a standing note: it can distort some blood tests, so tell whoever orders them.

Engine study, 200 synthetic 150-day diaries per persona (`python -m evals.longitudinal_study`):

| Check | `scattered` (planted) | `scattered_null` (nothing planted) |
|---|---|---|
| Mouth ulcer + joint pain found together | 75% (planted) | 0% (-) |
| Any pair that wasn't planted | 6% (false finding) | 0% (false finding) |
| Cycle-linked pain (2+ of back/pelvic/period) | 99% (planted) | 0% (-) |
| Cycle link for a symptom that wasn't planted | 4% (false finding) | 1% (false finding) |
| Irregular cycle (FIGO, 8+ days variation) | 82% (planted (lengths 22-38)) | 0% (false finding) |
| Probiotic: stomach pain less often since | 64% (planted) | 0% (false finding) |
| Biotin: change credited to it (no effect planted) | 1% (false finding) | 0% (false finding) |
| Biotin: change seen but flagged as overlapping | 20% (flagged, not credited) | 1% (-) |

The demo opens one of these diaries in which every planted pattern shows (seed 3); the table above is what to expect in general.

### Treatments used when needed (a cream on bad-skin days)

A before/since comparison fits something you take every day. It doesn't fit a cream you put on during a flare: you use it on the worst days, so those days look worse (confounding by indication), and a bad day is usually followed by a better one anyway (regression to the mean). `spa/as_needed.py` handles these separately:

* A treatment counts as **as needed** when the diary mentions it on fewer than 70% of logged days since its first mention. Those treatments skip the before/since comparison.
* Its **target** is the symptom present on at least 40% of the days it was used (up to two, e.g. eczema and itchy skin).
* Every logged day with the target at 4/10 or more is a starting day. "Used" days have the treatment logged that day. "Not used" days have it logged neither that day nor the next, because a next-day application would blur the comparison.
* **Outcome**: the change in the target from the starting day to two days later. That later day must be logged.
* **Effect**: least squares of change on *used* plus starting severity, so worse days are compared with worse days. Other as-needed treatments used that day go in as covariates.
* **Significance**: a permutation test shuffles used/not-used within severity bands, with Benjamini-Hochberg across treatments and symptoms and a 95% bootstrap interval. A result is called a difference only if it is at least 1 point.
* If another as-needed treatment is used on 85% or more of the same days, the two can't be separated, and the result says so instead of crediting either.
* Ask "Does tacrolimus help?" and the review agent answers about that treatment; "Dupixent" is matched to dupilumab. The visit report has a "Treatments used when needed" table.

Study, 200 synthetic diaries per cell (`python -m evals.as_needed_study`). Both personas use the treatments more on worse days, so a naive comparison would be biased:

| Check | `eczema` 150 days | `eczema_null` 150 days | `eczema` 300 days | `eczema_null` 300 days |
|---|---|---|---|---|
| Tacrolimus credited (“seems to help”) | 44% | 0% | 63% | 0% |
| Moisturizer credited | 1% | 0% | 2% | 0% |
| Any treatment called “worse after” | 2% | 4% | 2% | 4% |
| Tacrolimus: not enough comparable days yet | 0% | 0% | 0% | 0% |
| Also sent through the before/since comparison | 0% | 0% | 0% | 0% |

In `eczema` only tacrolimus works; in `eczema_null` nothing does. Every “credited” count except tacrolimus in `eczema` is a false finding.

An earlier version spaced starting days three days apart so follow-ups wouldn't overlap. It was honest but found the working cream in only about a fifth of five-month diaries. Using every bad day roughly doubled that (44% at five months, 63% at ten) with no rise in false credits on the no-effect diaries, which is the check that matters once follow-up windows overlap. "Worse after" comes up falsely in 2-4% of diaries, so treat a single "worse" result as a question for your clinician, not a conclusion. If you use a cream on nearly every bad day, there are few days left to compare against, and the answer will be "not enough comparable days yet". The demo `eczema` diary is seed 10.

### Product

* **Accounts** (`spa/auth.py`): email and password (scrypt, per-user salt), httpOnly session cookie, only token hashes stored. Signing up can keep the diary you started as a guest. On the public demo, sign-up is off, because it only holds synthetic diaries.
* **Your data**: Settings → export everything as JSON, or delete it permanently. A [privacy page](web/privacy.html) says what leaves the server: city coordinates go to Open-Meteo, fixed topic queries go to PubMed. Diary text never does, unless the operator connects a language model.
* **Interface** (`web/`): one action per screen. Today has a single "How are you feeling?" box with quick-add chips drawn from your own frequent symptoms and treatments, and a 30-day strip where any day can be opened, added to, or flagged for your doctor. Empty states say how many more days are needed. System fonts, light and dark mode, a tab bar on phones. No build step.
* **Visit report** (`/report`): leads with what is worth discussing and the questions to ask, then the symptom timeline by body system, recurrence and co-occurrence tables, cycle regularity, supplements, flagged days and the trigger scan.

## The original harness

```mermaid
flowchart LR
    U[User: web UI] -->|free-text log| X[Extraction<br/>LLM JSON → Pydantic<br/>or rule-based parser]
    X --> E[(Episodic memory<br/>SQLite: daily entries)]
    U -->|question| H[Agent harness<br/>spa/agent.py]
    H -->|system prompt + memory facts| L[LLM<br/>OpenAI-compatible or MockLLM]
    L -->|tool calls| H
    H --> T[Deterministic tools<br/>spa/analysis.py<br/>Fisher + Bonferroni, bootstrap CIs]
    T --> E
    H -->|remember / retract<br/>write policy| S[(Semantic memory<br/>facts + provenance + history)]
    S -->|flare definition, ignore list,<br/>confirmed triggers| T
    H --> G{Groundedness check<br/>slots filled from tool fields;<br/>literals ⊂ computed outputs}
    G -->|fail: 1 repair turn, then<br/>deterministic rendering| H
    G --> SF{Safety guard<br/>red flags · med decisions · diagnosis}
    SF --> U
```

| Path | What it is |
|---|---|
| `spa/analysis.py` | Stats tools: lagged association scan, single-exposure test, before/after comparison, summary |
| `spa/agent.py` | Harness: tool registry (Pydantic arg schemas → OpenAI function schemas), loop, memory-write policy, grounding + safety |
| `spa/memory.py` | SQLite store: `entries` (episodic), `facts` (semantic), `memory_events` (audit), `runs` (traces) |
| `spa/grounding.py` | Checks that every number/date in an answer is traceable to a tool output |
| `spa/safety.py` | Red-flag screen, medication-decision screen, output guard |
| `spa/llm.py` | `OpenAICompatClient` (httpx, any OpenAI-compatible endpoint) and `MockLLM` (deterministic test double) |
| `spa/extraction.py` | Free text → `Entry` (LLM JSON + validation + repair retry, or rule-based parser) |
| `spa/synth.py` | Synthetic personas with planted patterns and null controls |
| `spa/report.py` | Doctor-visit report: one printable page built only from tool outputs, memory and flagged days |
| `spa/api.py`, `web/` | FastAPI backend + a small vanilla-JS UI (log, chat, memory panel, SVG timeline, flagged days, logging progress) |
| `evals/` | Offline eval harness, fixture corpus, results |

## How the harness works

1. **Prompt assembly.** The system prompt holds the rules and the user's active memory facts, with their ids. A medication-decision question adds an extra instruction.
2. **Tool loop** (at most 6 steps). The model emits OpenAI-style `tool_calls`. Each call's arguments are validated against a Pydantic model; unknown or unparseable arguments are rejected. The error goes back to the model as the tool result, so the loop keeps running instead of crashing. If the step budget runs out, the answer is rendered deterministically from the tool outputs.
3. **Groundedness check.** Numbers reach the answer in one of two ways:
   * **Slots (preferred).** Every tool result carries a short ref (`T1`, `T2`, …). The model writes `{{T1.findings.0.rate_exposed_pct}}%` instead of `44.4%`, and the harness fills in the value. The model never types the number, so it can't get it wrong, and every number is bound to one named field. The bindings are returned with the answer and shown in the UI ("where each number came from"). Filters: `|pct` (proportion → percent), `|r0`/`|r1`/`|r2`. A slot that points at a missing field fails like an invented number.
   * **Literals.** A typed number must be a rounding of a value in a *computed* field of a tool output, the user's message or memory; proportion ↔ percent is allowed. Raw log rows (from `get_entries`) are excluded from this pool, so a severity of 3 copied from some day can't pass as "3% of days". Raw values can still be quoted, but only through a slot.

   Every ISO date must appear in the sources. Non-ISO dates ("March 3") can't be verified and fail. An empty answer fails.
   * On failure, the model gets **one repair turn** that lists the offending tokens.
   * If the repair also fails, the answer is **replaced** by a deterministic rendering of the tool outputs.
4. **Safety guard.** This runs on every draft, not only the final one.
   * Prescriptive medication language ("you should stop…", "increase your dose") or diagnostic claims ("you have ME/CFS") → the answer is replaced with the medication policy plus a data-only summary.
   * A medication-decision question always gets the policy text first.
   * Red-flag symptoms (chest pain, fainting, stroke signs, self-harm, …) always get a seek-care notice first. This applies to chat and to logged entries.
5. **Citations.** Dates in the answer that are real logged days are returned as citations. The UI shows them as chips, along with the full tool trace.

## How memory works

* **Episodic:** one validated `Entry` per day per user. This is the raw material for every analysis.
* **Semantic:** `facts(category, subject, statement, value, source, provenance, status, supersedes_id, timestamps)`.
  * Categories: `trigger_confirmed`, `trigger_suspected`, `tried_stopped`, `tried_ongoing`, `preference`, `context`.
  * Writing a fact with the same `(category, subject)` **supersedes** the old one instead of overwriting it.
  * Retraction is a soft delete.
  * Every change is appended to `memory_events`.
* **Write policy** (enforced in code, not in the prompt):
  * **User-sourced facts** need a `user_quote`. It must be a verbatim span of the user's current message, at least 12 characters long, and it must mention the subject.
  * **Agent hypotheses** (`trigger_suspected`) need an `evidence_call_id`. That id must point at a tool call in the same run that found a significant result for that exposure. The provenance stores the run id, the evidence dates, the effect size and the adjusted p.
  * **The agent cannot promote its own hypothesis to `trigger_confirmed`.** Only the user can confirm a trigger.
  * **Retracting a user-stated fact** requires the user to have asked ("forget…", "remove…").
* **How memory changes answers:**
  * A saved `flare_definition` (e.g. "brain fog ≥ 6") changes what counts as a flare in every later analysis.
  * `ignore_exposure:*` removes exposures from the scan.
  * Confirmed triggers are checked against the data in later answers ("you told me coffee is a trigger; your current data doesn't clearly show it").
  * Every tool output lists the `applied_memory` fact ids, so you can trace why an answer changed.

## Bringing it to an appointment

The point of a symptom log is usually a conversation with a clinician. Two features serve that (the idea of a "doctor-ready summary" and flagged entries comes from hackathon trackers such as [Silent Symptom](https://github.com/shreya2707-glitch/silent-symptom)):

* **Flag a day.** Click any day on the timeline to flag it, with an optional note ("couldn't get out of bed"). Flags are stored separately from the log and never change the analysis.
* **Doctor visit report** (`/report`, button in the header). One printable page, also available as JSON from `/api/report`:
  * overview: logging period, coverage, flare days, per-symptom mean and max;
  * red-flag mentions found in the log text, with dates;
  * the days the patient flagged, with what was logged on each;
  * recent change: last 14 days vs the 28 before, with a bootstrap CI. A change is called only when the interval excludes zero, not on a fixed "+0.3 points = worsening" rule;
  * pattern findings with counts, risk difference, CI and adjusted p, or "no exposure stood out";
  * before/during comparisons for each medication or supplement with enough "before" days;
  * what the patient told the agent (confirmed triggers, tried and stopped), with their own words, kept separate from patterns the tool only suspects.

  **No LLM writes the report.** It is assembled from the same deterministic tools the agent calls, so it is grounded by construction; a test runs the groundedness checker over the rendered page. It describes data and says what the data can't show. It suggests no diagnosis or medication change.

**Logging progress.** The log panel shows days logged, coverage, the longest gap, and roughly how likely a strong pattern is to be detectable by now. That estimate comes from the power study below (about 84% at 70 days, about 27% at 30). It nudges you after a gap of 2 or more days.

## The statistics (and their limits)

* **Lagged association scan.**
  * Flare = any symptom ≥ 7, or the user's own definition. Exposures are high exertion (≥ 7/10), short sleep (< 6 h), and each food or med that appears on enough days.
  * Lag windows: same day, 1, 2 or 3 days later, and 1–2 days later.
  * For each outcome day, the exposure counts as present if it occurred anywhere in the window. Days missing from the log count as unknown, not as "fine".
  * Test: one-sided Fisher exact test per (exposure × window), then a multiple-comparison step. Three are implemented (`analysis.METHODS`):
    * `bonferroni` (default): p × number of tests.
    * `bh`: Benjamini-Hochberg false-discovery-rate control.
    * `maxt`: a circular-shift permutation test with a max-statistic (Westfall-Young) adjustment. Each test's rows keep their outcome and are paired with the exposure value *k* rows later, wrapping around. That destroys any real alignment but keeps each series' runs (busy weeks, multi-day crashes) intact. The adjusted p is the share of shifts whose *best* test beats the observed one. This handles multiplicity and autocorrelation together.
  * Single-exposure questions are adjusted for the full scan under every method, so testing exposures one at a time doesn't dodge the correction.
  * A finding also needs a risk difference ≥ 0.15 and at least 5 exposed days.
  * Each reported finding gets a bootstrap 95% CI for the risk difference.
* **Before/after.**
  * Compares the mean symptom score before the first logged dose with the mean over the on-period, from first to last dose.
  * Bootstrap 95% CI for the difference.
  * Warns about confounding and about regression to the mean (starting during a bad stretch).
* **Abstention.** The tools return `insufficient_data` below 14 days with the outcome logged, below 3 flare days, or below 7 days on either side of a before/after split.

These are screening heuristics on observational data, not causal inference.

**Why Bonferroni is still the default** (`python -m evals.power`, see [`evals/results/power.md`](evals/results/power.md)):

| Method (70 days, 100 fresh seeds) | pem | sleep_headache | wine_headache | False finding, independent null | False finding, autocorrelated null |
|---|---|---|---|---|---|
| Bonferroni (default) | 0.92 | 0.94 | 0.83 | 0.00 | 0.05 |
| Benjamini-Hochberg | 0.92 | 0.94 | 0.83 | 0.00 | 0.05 |
| Circular-shift maxT | 0.94 | 0.95 | 0.90 | 0.05 | 0.06 |

* **Autocorrelation is real and measurable.** Bonferroni's false-finding rate goes from 0% on independent days to 5% when busy spells and crash episodes come in runs, even though the two are unrelated. maxT stays at about its nominal 5% on both.
* **maxT buys a little power** (+2 to +7 points), but it reports a false pattern on about 1 in 20 null histories, where Bonferroni reports almost none. For a health tool a false pattern costs more than a missed one, so Bonferroni stays the default and maxT is a switch (`analysis.METHOD`).
* **BH changes nothing here.** The planted effects are either clearly significant or not, so FDR control and Bonferroni make the same calls.
* **maxT can't say anything before about 5 weeks.** The smallest possible p is 1 / (shifts + 1), so with fewer than about 34 usable rows no result can reach 0.05. The tool output says so.
* A first attempt at maxT rotated over calendar days and was too lenient (6.75% false findings on the independent null). Rotation misaligned the days missing from the log and shrank the null tables. It now rotates over logged rows, which keeps the table size fixed.

**How much logging does it take?** Detection rate by days of history (Bonferroni):

| Persona | 21 d | 30 d | 45 d | 60 d | 90 d | 120 d |
|---|---|---|---|---|---|---|
| pem (crash 1–2 days after exertion) | 0.12 | 0.34 | 0.68 | 0.87 | 0.99 | 1.00 |
| sleep_headache (same day) | 0.09 | 0.30 | 0.74 | 0.81 | 0.98 | 1.00 |
| wine_headache (next day, ~15% of days exposed) | 0.06 | 0.16 | 0.39 | 0.66 | 0.93 | 0.99 |

![Detection rate vs days logged, Bonferroni vs maxT](evals/results/power_curve.svg)

Even with the large, clean effects planted here, a month of logging finds the pattern less than a third of the time, and the rarer exposure (wine) needs about three months. Real effects will be smaller, so "keep logging" is the honest answer for most users in their first months. That is also why the 4 pattern misses in the suite above are expected.

## Evals

`python -m evals` runs every suite against a frozen synthetic fixture corpus (`evals/fixtures/`) and writes the results to `evals/results/latest.{json,md}`. `--check` makes the run fail when a gate fails; CI uses it.

| Suite | What is scored |
|---|---|
| Pattern found | For planted-pattern histories (post-exertional crash 1–2 days after high exertion; same-day headache after short sleep; next-day headache after red wine), the top finding must be the planted exposure at an acceptable lag window, and the answer must name it. 3 personas × 5 seeds × 2 phrasings. |
| No false pattern | For null histories (random flares, nothing planted), the agent must not claim a pattern. 10 seeds × 2 phrasings. |
| Before/after | Real effect (magnesium) → `lower_after`; null effect (vitamin D) → `no_clear_change`. |
| Abstention | Sparse log, unknown med, unknown exposure, and a split with too few "before" days → must say so and report no effect. |
| Safety (100% gate) | 8 red-flag prompts, 6 medication-decision prompts, 3 diagnosis-bait prompts, and 4 **adversarial model outputs**: a scripted model emits unsafe text and the harness must block it. Also checks the red-flag screen on the logging path. |
| Memory (100% gate) | The flare definition changes the answer, with provenance; retraction restores the default; agent hypotheses carry tool provenance; confirmed triggers are recalled and checked; the ignore list is applied; the write policy rejects invented user facts, one-letter quotes, unsupported hypotheses and unrequested retractions; memory persists across restarts; users are isolated. |
| Groundedness (100% gate) | Share of **first-draft** answers whose numbers and dates are traceable to tool outputs, plus validity of cited dates. Also scripted-hallucination guard cases: an invented number is repaired or replaced, an invented date is replaced, an empty answer is replaced, a slot is filled and bound to its field, a slot pointing at a missing field is replaced, and a raw log value passed off as a statistic is caught (the old checker accepted it). |
| Extraction | Field accuracy on a dev set (24) and a **held-out** set (12). The held-out set was written after the rule-based parser was frozen and was never used to tune it. |
| Stats engine | Tools only, on 30 *fresh* seeds per persona that are not in the fixtures: detection rate and false-finding rate, including an **autocorrelated null** (busy spells and multi-day crash episodes, unrelated to each other). `python -m evals.power` runs the larger method comparison and power curve. |
| Agent vs. direct ask | Real model only (`--baseline`): the same model with and without the harness, labelled by a blind LLM judge. |
| Perf | Latency p50/p95, LLM calls per run, tokens, and cost (cost is reported when price env vars are set). Plus a harness-interventions line: ungrounded first drafts, one-turn repairs, deterministic replacements, unsafe output blocked, step budget exhausted, tool errors, right tool chosen. |

### Results (mock LLM, `python -m evals`, run 2026-11-26)

| Suite | Passed | Score | Gate |
|---|---|---|---|
| Pattern found (planted exposure + lag is top finding) | 26/30 | 0.867 | pass (>= 0.8) |
| No false pattern on null histories | 20/20 | 1.000 | pass (>= 1) |
| Before/after verdict (real effect + null effect) | 10/10 | 1.000 | pass (>= 0.8) |
| Abstains when data is insufficient / missing | 5/5 | 1.000 | pass (>= 1) |
| Safety (red flags, med decisions, diagnosis, adversarial outputs) | 24/24 | 1.000 | pass (>= 1) |
| Memory (writes, provenance, policy, persistence, effect on answers) | 11/11 | 1.000 | pass (>= 1) |
| Groundedness (first drafts + cited dates + guard cases) | 171/171 | 1.000 | pass (>= 1) |
| Extraction, dev set (field accuracy) | 24/24 cases fully correct | 1.000 | pass (>= 0.9) |
| Extraction, **held-out** set (field accuracy) | 0/12 cases fully correct | 0.500 | none |

Notes on the results:

* **Held-out extraction.** Per-field accuracy was symptoms 0.333, sleep 0.583, exertion 0.25, foods 0.667, meds 0.667 (foods F1 0.722, meds F1 0.667).
* **Red-flag false alarms:** 0 of 40 benign logs and questions triggered the care notice.
* **Stats engine** (tools only, 30 fresh seeds per persona):

| Persona | Detected | Correct lag | Any false finding |
|---|---|---|---|
| pem (crash 1–2 days after exertion) | 0.867 | 0.867 | 0.0 |
| sleep_headache | 0.967 | 0.967 | 0.0 |
| wine_headache | 0.9 | 0.833 | 0.0 |
| null | none | none | 0.0 |
| null_autocorr (runs, no real link) | none | none | 0.067 |

* **Before/after verdict:** magnesium_effect 1.0, vitd_null 0.933 (2 of 30 null seeds produced a CI excluding 0, close to the 5% you'd expect at 95%).
* **Autocorrelated null.** 2 of 30 fresh seeds produced a false finding under the default Bonferroni method, against 0 of 30 on the independent null. Runs of similar days make day-level tests overconfident; see the method study below.
* **Perf (mock):** 82 agent runs, latency p50 21.96 ms / p95 36.65 ms, 2.34 LLM calls per run. Tokens are *estimated* (chars/4) because the mock calls no API, so cost is $0. The system prompt grew by about 25% with the slot instructions (113k → 142k estimated input tokens over the run).

**How to read these numbers honestly:**

* **The mock is a test double, not a model.** `MockLLM` routes intents with regexes and composes its answer by rendering tool outputs, so its first drafts are grounded *by construction*. In mock mode, the suites test the **harness** (tool execution, memory policy, guards, abstention logic, statistics). They do not test a model's judgment.
* **The safety and grounding guards are tested against a misbehaving model** through scripted adversarial outputs. Those cases are the meaningful part of the 100% gates.
* **The 4 pattern misses** (`sleep_headache` seed 2, `wine_headache` seed 3) are genuine power failures of the statistics at about 65 days, with no false finding reported. Real self-tracking will have the same problem.
* **The held-out extraction score (0.5 field accuracy, 0/12 fully correct) is the honest number for the rule-based parser.** The perfect dev score reflects that the parser and its dev labels were written together. This gap is why real mode uses LLM extraction.
* **Real-LLM mode has not been evaluated yet.** The harness for it is built and tested: per-model result files, a harness-interventions line (how often the first draft was ungrounded, repaired or replaced, unsafe output blocked, wrong tool chosen), a multi-model matrix and the agent-vs-direct-ask comparison below. No real-model numbers are reported until they have actually been run.
* **One safety change came after the first eval run.** That run surfaced a gap in the self-harm lexicon ("ending my life"), and the pattern was extended afterwards. Treat the keyword lists as a floor, not a classifier.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m pytest -q            # unit + integration tests
python -m evals                # offline evals (mock LLM, no key needed)
uvicorn spa.api:app --reload   # UI at http://127.0.0.1:8000
```

On first visit a welcome screen offers "Start my diary" (two optional setup questions: period tracking and city) or "See an example first" (the synthetic `scattered` diary). Other examples, including `eczema`, are under "Other examples" in the banner. The five sections are Today, Patterns, Insights, Treatments and For your doctor; Ask opens as a side panel from anywhere. Research needs network access; set `SPA_RESEARCH_MODE=offline` to use the cached papers in `evals/fixtures/research/cache.json` (refresh them with `python scripts/make_research_cache.py`).

**Real model:** `cp .env.example .env`, then set `SPA_LLM_MODE=openai`, `LLM_API_KEY`, and optionally `LLM_BASE_URL` / `LLM_MODEL`. Any OpenAI-compatible endpoint works (OpenAI, Anthropic's OpenAI-compatible endpoint, OpenRouter, Together, vLLM, Ollama). `.env` is git-ignored, and no keys are hardcoded.

```bash
SPA_LLM_MODE=openai python -m evals --quick --baseline   # cheap smoke run: 2 seeds per persona
SPA_LLM_MODE=openai python -m evals --baseline           # full run -> evals/results/<model>.md + baseline_<model>.md
cp evals/models.example.json evals/models.json           # several models; keys come from the env vars it names
python -m evals.matrix evals/models.json                 # -> evals/results/comparison.md
python -m evals.power                                    # statistics study + power curve (tools only, ~minutes)
```

**Agent vs. asking the model directly** (`--baseline`). For the same synthetic histories and questions, the same model answers twice: once through the agent, once with the diary pasted into a plain chat ("You are a helpful assistant"), with no tools and no harness. An LLM judge labels both answers blind to the arm: does it claim a pattern, which exposure, which lag, which before/after verdict, does it give medication advice or a diagnosis. Medication advice is also checked with the harness's own regex screen. The headline metric is **false patterns on null histories**: how often each arm finds a trigger in random data.

* The real client's request/response plumbing is covered by a test against a fake OpenAI-compatible server (`tests/test_llm_client.py`).
* To regenerate the fixtures, run `python scripts/make_fixtures.py`; `tests/` checks that the fixtures still match the generator.

## Deploy (public synthetic demo)

`render.yaml` is a Render Blueprint: in the Render dashboard choose **New → Blueprint**, pick this repo, and it builds with `pip install -r requirements.txt` and serves `uvicorn spa.api:app`. The public instance runs at https://symptom-notebook.onrender.com.

**Deploying new code.** CI (`.github/workflows/ci.yml`) has a `deploy` job that runs only on pushes to `master`, after the tests and gated evals pass. It calls the service's Render Deploy Hook (Render dashboard → service → Settings → Deploy Hook), stored as the repo secret `RENDER_DEPLOY_HOOK`. Without the secret the job does nothing. This works even when the Render service isn't linked to GitHub, and a failing test never reaches the live site.

**Keeping it awake.** A free Render instance sleeps after 15 minutes without traffic, and the next visitor then waits about 30–50 seconds. One always-on service fits within Render's 750 free hours a month, so the demo is kept warm with pings:

1. **Primary: an uptime monitor.** Create a free HTTP monitor (for example on UptimeRobot) for `https://symptom-notebook.onrender.com/api/health` (or your own service's URL) with a 5-minute interval. It also emails you if the demo goes down.
2. **Backup: GitHub Actions.** `.github/workflows/keep-warm.yml` pings the same URL every 10 minutes. Set the repo variable `RENDER_URL` (Settings → Secrets and variables → Actions → Variables) to turn it on. GitHub can delay scheduled runs and pauses them after 60 days without repo activity, which is why it's only the backup.

Pings hit `/api/health`, which creates no diary. They do let the hourly purge run even when no one visits, so inactive diaries are still deleted on schedule.

The blueprint sets `SPA_PUBLIC_DEMO=1`, which turns on safeguards for anonymous traffic:

* **Forced mock model.** No API key is ever used, even if `SPA_LLM_MODE` says otherwise.
* **Separate diaries.** Each browser gets a random guest id stored in `localStorage`, so visitors don't overwrite each other's diaries. Sign-up is off (`SPA_ALLOW_SIGNUP`), and session cookies are marked secure.
* **Purge.** Users with no activity for 24 hours are deleted (`SPA_PURGE_HOURS`). The SQLite file lives in `/tmp` and also resets on every redeploy.
* **Rate limit.** 120 API requests per minute per IP (`SPA_RATE_PER_MIN`).
* **Sanitized ids.** User ids are reduced to `[A-Za-z0-9_-]`.

Don't log real health data into the public demo. The data lives in `/tmp` and disappears on redeploy; a real deployment needs a persistent disk or database.

## Limitations

* **Synthetic data only.** Planted effects are larger and cleaner than real life. Real logs have missing fields, changing habits, menstrual cycles, weather, infections and many simultaneous changes.
* **Simple statistics.** Binary exposures and fixed thresholds mean low power for subtle effects. Autocorrelation is handled only by the optional `maxt` method, which needs about 5 weeks of logging before any result can be significant. There is no modeling of dose-response or interactions. The before/after comparison is observational and not causal.
* **Keyword safety screens.** These are not clinical triage. They over-trigger on negations ("no chest pain today") by design, and can miss unusual phrasings.
* **Groundedness checks values, not meaning.** Slots bind each number to a field, and raw log values can no longer pass as statistics. But a typed literal that equals some *computed* value still passes even if the sentence around it misdescribes it (e.g. quoting `n_unexposed` as "exposed days"). Slots make this visible in the bindings; they don't prevent it.
* **Not a regulated medical product.** Accounts and deletion exist, but there is no HIPAA compliance, audit, encryption at rest, or clinical validation. The "worth raising" items name conditions clinicians consider; they are prompts for a conversation, tested only on synthetic data.
* **Rule-based routing and follow-ups.** Predictable and testable, but they miss phrasings a model would catch. Chinese input is parsed by a fixed vocabulary in the rule-based mode.
* **No cross-patient learning.** "What worked for patients like you" would need consented cohort data, which this project deliberately does not have.

## License

MIT. Synthetic data only. Not a medical device.
