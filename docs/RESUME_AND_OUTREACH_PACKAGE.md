# 📄 Argus — Institutional Resume Bullets & Candidate Outreach Package

This document contains publication-ready resume bullets, cover letter snippets, and outreach pitches tailored for Quantitative Hedge Funds, Alternative Investment Funds (AIFs), Family Offices, and FinTech/RegTech roles.

---

## 💼 High-Impact Resume Bullets (Tailored for Quant / RegTech / Quant Dev Roles)

### Option 1: Quantitative Research & Machine Learning Focus
> **Quantitative Asset Management & RegTech System Architect | Argus** *(Python, PyTorch, ReportLab, TimescaleDB, Streamlit)*
> - Engineered an end-to-end institutional quantitative monorepo spanning feature engineering, neural state-space models (Mamba-3 + Heterogeneous GAT + Lead-Lag Path Signatures), risk budgeting, and SEBI regulatory compliance across 48 NIFTY 50 constituents (2018–2026).
> - Enforced strict anti-overfitting protocol via Combinatorial Symmetric Cross-Validation (CSCV) and Deflated Sharpe Ratio ($DSR$) with exact multiple-testing penalization ($N=50$ trials), isolating genuine rough volatility and path signature risk compression (5.51% annualized volatility vs 12.89% benchmark; -8.10% max drawdown).
> - Developed automated 4-pillar fundamental equity research generator and pure-Python ReportLab PDF tear-sheet engine delivering LP-ready reporting with zero external C-dependencies.

### Option 2: Quantitative Developer / Financial Engineering Focus
> **Quantitative Systems Engineer | Argus Platform** *(Python, PyTorch, Pandas, FastAPI, Git, CI/CD)*
> - Implemented 5-package modular monorepo (`argus-core` $\to$ `argus-data` $\to$ `argus-alpha` / `argus-portfolio` $\to$ `argus-sentinel`) with 73 unit tests (100% clean Ruff linting & Mypy strict typing), deterministic seeding, and strict `Decimal` accounting convention (`ROUND_HALF_EVEN`).
> - Built portfolio risk allocation engine implementing Hierarchical Risk Parity (HRP) covariance clustering, Meta-Gated fractional Kelly sizing, and Meucci Entropy Pooling with SEBI Cat-III single-entity concentration constraints ($\le 9.5\%$).
> - Integrated immutable SHA-256 cryptographic audit ledger recording every trade decision, model parameter configuration, and compliance check with tamper-evident HMAC validation.

### Option 3: RegTech / Quantitative Compliance & Governance Focus
> **RegTech & Quantitative Compliance Architect | Argus Sentinel** *(Python, Streamlit, RAG, NLP)*
> - Encoded 31 consolidated SEBI circulars (June 2026 Master Circular) and the Income Tax Act 2025 into an auditable compliance engine with automated 90-day verification tracking.
> - Built domain-specific Regulatory RAG Copilot with strict confidence gating ($<0.30$ refusal) and automated legal section citation generation.
> - Deployed interactive Streamlit executive dashboard featuring real-time compliance status cards, dynamic NAV trajectory tracking, and 1-click institutional PDF report generation.

---

## 🎯 Direct Pitch / Email Template for Mavira AIF & Fund Allocators

**Subject:** *Argus Quantitative & RegTech Monorepo Deliverable (Mavira AIF Brief Case Study)*

Dear [Hiring Manager / Investment Committee / Allocator Name],

I am pleased to share the completed case study and institutional deliverables for **Argus**, an end-to-end quantitative asset management and RegTech operating system designed specifically for Alternative Investment Funds (SEBI Category III AIFs) and quantitative desks.

**Key Deliverables Attached & Repository Links:**
1. **Executive 1-Page Case Study PDF:** [`docs/Argus_Executive_Case_Study.pdf`](docs/Argus_Executive_Case_Study.pdf)
2. **Institutional 2-Page Investor Tear-Sheet PDF:** [`docs/investor_tearsheet.pdf`](docs/investor_tearsheet.pdf)
3. **Interactive Investor & RegTech Portal:** Built in Streamlit (`apps/dashboard/app.py`) featuring Executive NAV tracking, HRP risk budgeting, live SEBI audit checks, and automated 4-pillar research notes.
4. **Open-Source Monorepo:** [github.com/PriyanshGadia/Argus](https://github.com/PriyanshGadia/Argus) (73 passing tests, clean Mypy strict typing, 100% zero-fabrication backtest gate).

### Summary of What Was Built:
- **Anti-Overfitting Discipline:** Rather than present synthetic, unpenalized backtests, all strategies were evaluated under Combinatorial Symmetric Cross-Validation (CSCV) and Deflated Sharpe Ratio ($DSR$) across 48 NIFTY equities (2023–2026 OOS). The findings show that while directional alpha is regime-constrained in secular bull markets, **Rough Volatility and Lead-Lag Path Signatures achieved massive volatility suppression (5.51% vs 12.89% benchmark) and contained drawdown to -8.10%**.
- **SEBI Master Circular 2026 Compliance:** Real-time single-entity concentration checks ($\le 10\%$) and gross leverage limits ($\le 200\% \text{ NAV}$) logged into an immutable SHA-256 cryptographic audit ledger.
- **Client Communication:** Automated generation of 4-pillar fundamental research notes and LP-ready printable PDF tear-sheets.

I would welcome 15 minutes to demonstrate the live portal and discuss how this architecture addresses quantitative risk, compliance, and client communication.

Best regards,  
**Priyansh Gadia**  
[GitHub Profile](https://github.com/PriyanshGadia) | [Repository](https://github.com/PriyanshGadia/Argus)
