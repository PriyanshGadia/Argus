# AGENTS.md — Argus Project Governance & Agent Operating Rules

This document is binding on any AI agent (Antigravity, Claude, Copilot, etc.) or human
contributor working in this repository. It exists because Argus spans three domains where
sloppiness is catastrophic instead of merely embarrassing: **quantitative finance
(fake backtests kill careers), financial/tax computation (money must round correctly),
and regulatory content (wrong SEBI/IT-Act text is a compliance liability)**.

If any instruction here conflicts with a ticket description, THIS FILE WINS. Flag the
conflict in the PR/commit message and proceed per this file.

---

## 0. Prime Directives (non-negotiable, in priority order)

1. **Never fabricate a result.** No invented Sharpe ratios, no synthetic backtest numbers
   presented as real, no "illustrative" outputs left unlabeled. If real data/compute isn't
   available, the code must clearly return `NotImplementedError` or a labeled stub — never
   a plausible-looking fake number.
2. **Never let a model touch capital allocation without passing the full validation
   gate** (Section 4). No exceptions, not even for demos.
3. **Never present regulatory/tax content without a citation and effective date**
   (Section 6). If unsure whether a rule is current, mark it `UNVERIFIED` — do not guess.
4. **Money is never a float.** All currency arithmetic uses `decimal.Decimal` with
   explicit rounding (`ROUND_HALF_EVEN`) matching accounting convention. `float`/`numpy`
   is fine for ML tensors, never for ledger/tax/NAV values.
5. **Every commit must leave the test suite green and coverage ≥ the current baseline.**
   Never merge red. Never silently lower a coverage threshold to make CI pass.

---

## 1. Repository Invariants (do not violate without explicit human sign-off)

- Monorepo boundaries are load-bearing: `argus-core` has **zero** dependency on
  `argus-alpha`/`argus-sentinel`/`argus-portfolio`. Dependency direction is strictly:
  `argus-core → argus-data → {argus-alpha, argus-portfolio, argus-sentinel} → argus-api`.
  If you find yourself importing "up" the stack, stop — the abstraction belongs lower.
- All cross-package contracts (Pydantic schemas, DB models) live in `argus-core`. No
  package redefines a shared schema locally "for convenience."
- One package = one deployable unit = one `pyproject.toml` = one owner of its own
  migrations/tests. Never scatter a package's tests outside `tests/unit/<package>/`.
- Database schema changes ONLY via Alembic migrations. Never hand-edit schema, never
  use `Base.metadata.create_all()` outside test fixtures.
- Every external SOTA claim (a paper, a repo, a benchmark number) referenced in code
  comments or docstrings must include: author/year, and where possible, a link. "SOTA"
  is not a citation.

---

## 2. Coding Standards

- **Typing:** `mypy --strict` clean, always. `Any` requires an inline comment justifying
  why (usually: 3rd-party lib has no stubs).
- **Linting/formatting:** `ruff check` + `ruff format`, zero warnings, enforced pre-commit
  and in CI. No `# noqa` without a reason comment.
- **Docstrings:** every public function touching a financial formula, ML architecture
  component, or regulatory rule must have a docstring containing:
  - the mathematical formula (LaTeX-in-comment or plain notation),
  - the primary source (paper/reg citation),
  - units and edge-case behavior (what happens at n=0, NaN, negative variance, etc.)
- **No magic numbers** in financial/statistical code — every constant (confidence level,
  barrier width, Kelly fraction cap, embargo period) is a named, documented parameter
  with a sensible, cited default.
- **Determinism:** every stochastic process (model init, CPCV fold generation, Monte
  Carlo stress test) takes an explicit `seed` parameter. No hidden global RNG state.
- **No premature live-trading code paths.** Any function capable of submitting a real
  order must be behind a `LIVE_TRADING_ENABLED` env flag that defaults to `False` and is
  loudly logged if `True`.

---

## 3. Testing Discipline

- **Unit tests** for every function; **golden-value tests** for every published formula
  (DSR, PBO, HRP, Kelly, triple-barrier, fractional diff) reproducing a known worked
  example from the source paper/book, not just "does it run."
- **Property-based tests** (Hypothesis) for numerical edge cases: empty series, all-NaN
  windows, zero variance, single-asset portfolios, perfectly correlated assets.
- **No test may depend on network access** unless explicitly marked
  `@pytest.mark.integration` and excluded from the default CI run.
- **Regression tests**: once a bug is fixed, the failing case becomes a permanent test.
- Coverage floor: **90% for `argus-core`/`argus-data`/`argus-portfolio`/`argus-sentinel`,
  85% for `argus-alpha`** (model code has more inherent branching/hardware-dependent
  paths — document any excluded line with `# pragma: no cover` + reason).

---

## 4. Anti-Overfitting / Backtest Integrity Gate (mandatory before ANY result is reported)

No performance number (Sharpe, return, hit rate) may be reported — in code output, in
a chat response, in the arXiv draft, in a demo — **without simultaneously reporting**:

1. Deflated Sharpe Ratio (DSR) and Probabilistic Sharpe Ratio (PSR)
2. Probability of Backtest Overfitting (PBO) via CPCV/CSCV
3. Number of trials/configurations tested to reach this result (for DSR's multiple-testing
   correction — if you tried 50 hyperparameter combos, that number must be in the DSR calc)
4. Out-of-sample period explicitly separated in time from all hyperparameter tuning
5. Transaction cost and slippage assumptions stated explicitly

**Any single-number "our model got X% return" claim without the above is treated as a
bug and must be rejected in review.** This is the single most important rule in this
file for the "credibility" half of the project's purpose — a beautiful backtest with no
DSR/PBO is worse than no backtest, because it actively damages trust when someone asks
the follow-up question.

- Causal factor screening (Section 1.2 of PLAN.md) required before any new factor is
  added to the feature set — correlation alone is not sufficient justification.
- All baseline comparisons (AQR TSMOM, foundation-model zero-shot forecasts) must run on
  **identical data, identical costs, identical CPCV folds** as RSMG-Net. Never compare
  against a baseline run under easier conditions.

---

## 5. Financial/Numerical Correctness Rules

- Currency values: `Decimal`, explicit `Currency` type (never a bare number), explicit
  rounding rule at every arithmetic boundary (define once centrally, reuse everywhere).
- Dates/times: all market data timestamps are timezone-aware (`Asia/Kolkata` for NSE/BSE,
  UTC internally for storage). Never a naive `datetime` in financial code.
- Trading calendars: use a maintained calendar library (e.g., `exchange_calendars`) for
  NSE holidays/sessions — never hand-roll a holiday list, it will go stale and silently
  corrupt backtests.
- Point-in-time correctness: any feature computed from fundamental/corporate-action data
  must respect **as-of-date** availability (no lookahead from restated financials, splits,
  or delayed filings). This is a common, career-embarrassing bug — treat it as a P0 class
  of defect.
- NAV reconciliation tolerance thresholds must be a named, configurable constant, never
  hardcoded inline in the reconciliation function.
- **Benchmark & Risk-Free Rate Convention:**
  * **Market-Neutral / Dollar-Neutral Spread Portfolios** ($\sum w_i = 0$): The benchmark hurdle rate is strictly **$R_f = 0.0\%$**, conforming to standard academic literature (Fama-French, Jegadeesh & Titman 1993) where long positions are self-financed by short proceeds with zero net invested equity capital.
  * **Directional / Long-Only / Net-Long Strategies** ($\sum w_i > 0$): The benchmark hurdle rate is the sovereign risk-free cash yield (e.g. **$R_f = 5.0\%$ annualized**, $R_f / 252$ daily), measuring true excess return over risk-free deposits.
  * All reported Sharpe, DSR, and PSR numbers must explicitly state which convention ($R_f=0\%$ vs $R_f=5\%$) was applied.

---

## 6. Regulatory & Tax Content Rules (Argus Sentinel specific)

Because SEBI regulations, the Income Tax Act, and GST notifications **change and have
already changed once during this project** (IT Act 2025 replacing the 1961 Act, SEBI's
June 2026 Master Circular consolidating 31 circulars):

- Every rule encoded in the compliance/tax engine is a **versioned record**, not a
  hardcoded `if` statement:
  RegulatoryRule(
  rule_id, section_ref, source_document, effective_date,
  superseded_by, superseded_date, text_excerpt, citation_url,
  last_verified_date, verified_by
  )

- No rule may be marked "current" without a `last_verified_date` within the last 90 days.
  Build a scheduled job that flags stale rules for re-verification.
- The RAG copilot must **always cite** the specific rule_id/section it drew its answer
  from, and must refuse to answer (not guess) if retrieval confidence is below threshold.
- Every rule/tax/compliance answer generated by the platform — UI, PDF report, or copilot
  chat — carries a fixed disclaimer footer: _"Decision-support simulation only. Not legal,
  tax, or investment advice. Verify against original source before acting."_ This is
  non-negotiable and enforced at the response-serialization layer, not left to callers to
  remember.
- Real client/investor deployment of tax/compliance output requires the operator to hold
  applicable registration (e.g., SEBI RA registration for published research) — this is a
  legal fact, not a code concern, but the README/product page must say so explicitly.

---

## 7. ML Model Governance

- Every trained model ships with a **Model Card** (architecture, training data window,
  known limitations, intended use, explicit "do not use for X" list) — following the
  Mitchell et al. 2019 Model Cards convention.
- Experiment tracking: every training run logged (config, seed, data hash, git commit
  hash, metrics) — no "I ran it locally and it worked" unlogged results.
- Model registry: promotion from "experimental" → "backtested" → "paper-trading
  candidate" → "live-eligible" is a explicit, auditable state transition, never implicit.
- Any new model architecture change requires re-running the full validation gate
  (Section 4) from scratch — no carrying forward an old DSR/PBO number after a code change.
- Shadow/canary period required before any model change affects live paper-trading
  capital: minimum 2 weeks running in parallel, logged, before cutover.

---

## 8. Security & Secrets

- No credentials, API keys, or `.env` values ever committed. `.env.example` only, with
  placeholder values.
- Investor/financial PII: field-level encryption at rest, access-logged, role-gated (RBAC:
  Fund Manager / Compliance Officer / Auditor / Investor views are hard boundaries, not UI
  suggestions — enforce server-side).
- All external API calls (Binance, Groq, yfinance, WorldQuant BRAIN, Numerai) wrapped
  with rate-limiting, retry-with-backoff, and circuit breakers. A flaky upstream must
  never crash the ingestion pipeline.
- Dependency scanning (`pip-audit` or equivalent) runs in CI on every PR.

---

## 9. Git / PR Workflow

- Branch naming: `phase-<n>/<ticket-id>-<short-desc>` (e.g., `phase-2/t015-rough-vol`).
- One ticket = one PR where feasible. Commit messages reference the ticket ID from
  `task.md`.
- PR description must include: what changed, why, which section of PLAN.md/task.md it
  fulfills, test evidence (coverage delta, DSR/PBO numbers if applicable), and any new
  open questions.
- Squash-merge to keep history readable; preserve meaningful intermediate commits only
  in long-running feature branches.
- CI gates (must all pass, no merge on red): `ruff check`, `ruff format --check`,
  `mypy --strict`, `pytest` with coverage floor, `pip-audit`.

---

## 10. Task & Documentation Workflow

- `task.md` is the single source of truth for ticket status. Update it in the same PR
  that completes the work — never let it drift stale.
- `walkthrough.md` gets a new entry per completed phase, summarizing what was built,
  where, and how it was verified (link file paths, don't just describe).
- Any deviation from `PLAN.md`/`implementation_plan.md` (e.g., swapping a library,
  changing a schema) must be recorded as a dated addendum in the same files, with
  rationale — never silently diverge from the documented plan.
- `research_sprint_bibliography.md` is a living document — re-run the relevant search
  queries every ~6-8 weeks (fast-moving fields: SSM architectures, foundation models,
  SEBI circulars) and append findings with dates, don't overwrite history.

---

## 11. Definition of Done (per ticket)

A ticket is NOT done until all of the following are true:

- [ ] Code implements the documented formula/architecture with cited sources
- [ ] Unit + golden-value + property tests written and passing
- [ ] `mypy --strict` and `ruff` clean
- [ ] Coverage floor maintained
- [ ] Docstrings complete per Section 2
- [ ] `task.md` updated
- [ ] If financial/regulatory: disclaimers and citations present (Sections 5/6)
- [ ] If ML model: model card written, experiment logged (Section 7)
- [ ] If touching validation/backtest code: Section 4 gate re-verified
- [ ] No TODOs left without a linked follow-up ticket ID

---

## 12. Observability (production-facing components)

- Structured logging (JSON) everywhere, with `request_id`/`run_id` correlation.
- Prometheus metrics for: ingestion latency, model inference latency, alert delivery
  success rate, audit-ledger hash-chain verification status, NAV reconciliation pass/fail.
- Sentry (or equivalent) wired for all services from day one, not added later.
- A daily automated job re-verifies the audit ledger's hash chain integrity end-to-end
  and alerts on any break — this IS the audit product's core value proposition, it must
  never silently fail.

---

## 13. Additional Hardening Features (build these — they're what separates "project" from "product")

1. **Data quality gate** (Great-Expectations-style) on every ingestion run: schema check,
   null-rate thresholds, outlier flags, freshness checks — reject/quarantine bad batches
   instead of silently poisoning downstream features.
2. **Feature store with versioning** — every feature has a version hash; a model's
   inputs are fully reproducible months later even if the feature computation code
   evolves.
3. **Idempotent ingestion jobs** — re-running a data pull for a given date must never
   duplicate rows; use upsert semantics keyed on (asset, timestamp, source).
4. **Backup/DR policy for TimescaleDB** — documented RPO/RTO, automated nightly backups,
   a tested restore procedure (untested backups don't count).
5. **Feature flags** for every experimental component (new model variant, new baseline)
   so they can be toggled without a redeploy.
6. **Human-in-the-loop gate** before any capital-affecting action in even paper-trading
   mode transitions to "live-eligible" status — a person must explicitly approve the
   promotion, logged in the audit ledger.
7. **Chaos/failure testing** for the ingestion → validation → model → portfolio pipeline:
   what happens when an upstream feed goes down mid-pipeline? Must degrade gracefully,
   never corrupt state.
8. **Semantic versioning for the regulatory rule engine** itself (Section 6) — treat the
   rule-set as a versioned artifact with its own changelog, exactly like software.
9. **Public, timestamped track record infrastructure** — the paper-trading equity curve
   and WorldQuant BRAIN/Numerai submissions must be logged to an append-only store from
   day one, so the track record is independently verifiable later, not reconstructable
   after the fact (which would be worthless as proof).

---

## 14. Escalation Rule

If at any point a task requires: (a) fabricating a result, (b) presenting unverified
regulatory content as verified, (c) skipping the validation gate to "show a nicer demo
number," or (d) any action that could constitute unlicensed investment/tax/legal advice
in production — **stop and surface the conflict explicitly instead of proceeding.**
This file exists specifically to make that the safe, expected default behavior.
