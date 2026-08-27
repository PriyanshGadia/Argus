# 🛡️ Argus — Institutional Quantitative & RegTech Operating System

[![CI Tests](https://github.com/PriyanshGadia/Argus/actions/workflows/ci.yml/badge.svg)](https://github.com/PriyanshGadia/Argus)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Architecture: Monorepo](https://img.shields.io/badge/architecture-modular_monorepo-orange.svg)](https://github.com/PriyanshGadia/Argus)
[![Governance: AGENTS.md](https://img.shields.io/badge/governance-AGENTS.md_enforced-green.svg)](AGENTS.md)
[![Regulatory: SEBI 2026 Master Circular](https://img.shields.io/badge/compliance-SEBI_Master_Circular_2026-blueviolet.svg)](packages/argus-sentinel)

**Argus** is an end-to-end, institutional-grade Quantitative Asset Management and RegTech platform designed for Alternative Investment Funds (SEBI Category III AIFs), quantitative hedge funds, and family offices. 

Argus bridges the gap between **rigorous anti-overfitting machine learning**, **portfolio risk budgeting (HRP & Kelly)**, **automated regulatory compliance (SEBI Master Circular 2026 & Income Tax Act 2025)**, and **plain-English investor communication**.

---

## 🏛️ Architecture & Monorepo Structure

Argus is structured as a strict modular monorepo governed by directional dependency rules (`argus-core` $\to$ `argus-data` $\to$ `{argus-alpha, argus-portfolio, argus-sentinel}` $\to$ `argus-api` / `dashboard`):

```
Argus/
├── packages/
│   ├── argus-core/          # Pydantic schemas, settings, exact Decimal currency types
│   ├── argus-data/          # Fractional differencing, Triple-Barrier labeling, CPCV, Rough Volatility & Path Signatures
│   ├── argus-alpha/         # RSMG-Net (Mamba-3 + GAT + Signatures), RSMG-Lite (GBDT), Canonical Baselines (TSMOM, Reversal)
│   ├── argus-portfolio/     # Hierarchical Risk Parity (HRP), Meta-Gated Kelly sizing, Meucci Entropy Pooling, Optimal Execution
│   └── argus-sentinel/      # SEBI Master Circular 2026 Engine, SHA-256 Audit Ledger, 4-Pillar Equity Research, Tear-Sheets
├── apps/
│   └── dashboard/           # Interactive Streamlit Investor & RegTech Portal (Executive, HRP, Compliance, Research Hub)
├── docs/
│   ├── preprint/            # arXiv research manuscript on Rough Volatility, Path Signatures & Inductive Bias
│   ├── benchmark_comparison_table.md # Transparent Before vs After Out-of-Sample Benchmark Table
│   └── investor_tearsheet.pdf # Auto-generated institutional 2-page binary PDF Tear-Sheet
└── scripts/
    ├── run_end_to_end_demo.py # Complete front-to-back orchestrated pipeline execution
    ├── fetch_real_fundamentals.py # Ingestion & caching of live verified accounting metrics
    └── audit_data_integrity.py # Production data quality gate (splits, gaps, NaNs)
```

---

## 📊 Empirical Findings & Institutional Benchmark Gate

In accordance with [`AGENTS.md`](AGENTS.md) Section 4 (*Anti-Overfitting & Backtest Integrity*), every reported performance metric is subjected to **Deflated Sharpe Ratio (DSR)**, **Probability of Backtest Overfitting (PBO)** via Combinatorial Symmetric Cross-Validation (CSCV), and explicit trial-count adjustments ($N$).

### Out-of-Sample Results (2023–2026, 48 Aligned NIFTY Constituents, Friction = 5 bps)

> **Methodology:** Market-neutral spread strategies ($\sum w_i = 0$) benchmarked against $R_f = 0.0\%$ (self-financing zero-net-equity convention). Long-only Buy & Hold benchmarked against $R_f = 5.0\%$ sovereign cash yield.

| Strategy / Model | Annualized Return | Annualized Volatility | Sharpe Ratio | Max Drawdown | Deflated SR (DSR) | CSCV PBO | Capital Allocation Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold (Equal-Weight Beta)** | **+17.49%** | **12.89%** | **0.97** ($R_f=5\%$) | **-16.44%** | **0.963** ($N=1$) | N/A | **FAILED ($PBO > 0.30$)** |
| **12-1M Momentum (Jegadeesh & Titman)** | **+0.69%** | **8.18%** | **0.08** ($R_f=0\%$) | **-12.27%** | **0.151** ($N=5$) | **0.57** | **FAILED ($PBO > 0.30$)** |
| **5-Day Short-Term Reversal (Lehmann)** | **-6.05%** | **8.25%** | **-0.73** ($R_f=0\%$) | **-22.21%** | **0.007** ($N=5$) | **0.68** | **FAILED ($PBO > 0.30$)** |
| **60-Day Low-Volatility Anomaly (Baker)** | **-5.22%** | **8.50%** | **-0.61** ($R_f=0\%$) | **-27.37%** | **0.012** ($N=5$) | **0.82** | **FAILED ($PBO > 0.30$)** |
| **RSMG-Lite (GBDT on Signatures & Rough Vol)**| **+1.68%** | **5.51%** | **0.31** ($R_f=0\%$) | **-8.10%** | **0.388** ($N=3$) | **0.87** | **FAILED ($PBO > 0.30$)** |
| **RSMG-Net (Deep Neural Composite)** | **+1.04%** | **6.36%** | **0.16** ($R_f=0\%$) | **-7.75%** | **0.024** ($N=50$) | N/A | **FAILED ($PBO > 0.30$)** |

### The Honest Empirical Finding
> [!IMPORTANT]
> **No quantitative strategy or machine learning model has yet cleared the institutional capital allocation gate ($PBO < 0.30, DSR \ge 0.95$).**  
> Rather than fabricate synthetic curve-fits, Argus transparently documents this negative/inconclusive finding: over the 2023–2026 secular bull market (+17.5% beta), market-neutral short legs suffered severe drag across classical factors and deep learning models alike. However, **Rough Volatility & Path Signatures demonstrated massive risk compression (volatility reduced from 12.89% to 5.51%, max drawdown capped at -8.10%)**.

> [!NOTE]
> **Trial-Count & Multi-Testing Disclosure:** All reported Deflated Sharpe Ratios ($DSR$) incorporate rigorous multiple-testing corrections across the exact total configuration count tested ($N=50$ for RSMG-Net, $N=3$ for RSMG-Lite, $N=5$ for canonical baselines, $N=1$ for Buy & Hold). No unadjusted single-run backtest results are presented.

---

## 🛡️ Argus Sentinel — RegTech & Investor Communication

While alpha models remain in simulation mode, **Argus Sentinel** provides a production-ready compliance, governance, and reporting platform:

1. **SEBI Cat-III AIF Compliance Engine:** Real-time validation of single-entity exposure limits ($\le 10\%$) and gross leverage ($\le 200\% \text{ NAV}$) per the consolidated June 2026 Master Circular.
2. **Cryptographic Audit Ledger:** SHA-256 hash-chained immutable audit log recording every portfolio rebalance, parameter tweak, and compliance check.
3. **4-Pillar Equity Research Note Hub:** Automated synthesis of verified accounting data (P/E, ROE, EV/EBITDA, Margins, Growth), valuation relative bands, operational catalysts, and regulatory risk factors.
4. **Investor Tear-Sheet Engine:** Instant generation of institutional 2-page print-ready PDFs (via ReportLab) and responsive HTML tear-sheets.

---

## 🚀 Quickstart & Reproduction

### 1. Prerequisites & Installation
Argus uses `uv` for high-performance dependency resolution:
```bash
# Clone repository
git clone https://github.com/PriyanshGadia/Argus.git
cd Argus

# Install all dependencies and packages in editable mode
uv sync
```

### 2. Run Monorepo Unit Test Suite
```bash
uv run pytest tests/unit -v
```
*73 tests covering statistical formulas, golden values, SEBI rules, HRP, ledger hash chains, and PDF rendering.*

### 3. Execute End-to-End Orchestrated Pipeline Demo
```bash
uv run python scripts/run_end_to_end_demo.py
```
*Executes Data Verification $\to$ HRP Risk Budgeting $\to$ SEBI Cat-III Audit $\to$ SHA-256 Ledger Logging $\to$ 4-Pillar Research Notes $\to$ Institutional PDF Tear-Sheet.*

### 4. Launch Interactive Investor & RegTech Portal
```bash
uv run streamlit run apps/dashboard/app.py
```
*Access the live interactive dashboard on `http://localhost:8501`.*

---

## 📜 Regulatory Notice & Disclaimer
*Decision-support simulation only. Not legal, tax, or investment advice. Verify against original regulatory source before acting. Argus Sentinel Quantitative & RegTech Operating System.*
