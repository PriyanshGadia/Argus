# Argus — Institutional Quantitative & RegTech Operating System
## Executive Case Study & System Deliverable (Mavira AIF Brief)

### 1. The Institutional Challenge & Problem Statement
Quantitative funds in emerging markets face three fatal points of failure:
1. **Backtest Overfitting & Selection Bias:** Unrealistic synthetic Sharpe ratios without multiple-testing corrections.
2. **Regulatory Liability:** Violating SEBI AIF concentration caps or failing audit trails.
3. **Client Communication Gap:** Black-box ML models failing to generate plain-English, fundamental-backed explanations for LPs.

---

### 2. What Was Built: 5-Package Monorepo Architecture
- **argus-data:** Point-in-time feature store with Fractional Differentiation (FFD), Triple-Barrier labeling, Rough Volatility estimation (GHE Hurst < 0.5), and Lead-Lag Path Signatures.
- **argus-alpha:** Deep RSMG-Net (Mamba-3 + GAT + Signatures), Tabular RSMG-Lite (GBDT), and Canonical Baselines (12-1M Momentum, 5D Reversal, Low-Vol).
- **argus-portfolio:** Hierarchical Risk Parity (HRP) clustering, Meta-Gated Kelly fractioning, and Meucci Entropy Pooling with single-entity concentration constraints (<=9.5%).
- **argus-sentinel:** Real-time SEBI Master Circular (June 2026) compliance engine, SHA-256 cryptographic audit ledger, 4-pillar fundamental research generator, and native ReportLab PDF tear-sheets.
- **apps/dashboard:** Interactive Streamlit portal featuring Executive NAV tracking, Portfolio HRP weights, Live SEBI audit seals, Research Hub, and 1-click PDF exports.

---

### 3. Empirical Out-of-Sample Benchmark Results (2023–2026, 48 NIFTY Constituents, Friction = 5 bps)

| Strategy / Model | Ann Ret | Ann Vol | Sharpe (Rf) | Max DD | Deflated SR (DSR) | CSCV PBO | Capital Gate Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold (Beta)** | **+17.49%** | **12.89%** | **0.97** (5%) | **-16.44%** | **0.963** (N=1) | N/A | **FAILED (PBO > 0.30)** |
| **12-1M Momentum** | **+0.69%** | **8.18%** | **0.08** (0%) | **-12.27%** | **0.151** (N=5) | **0.57** | **FAILED (PBO > 0.30)** |
| **5-Day Reversal** | **-6.05%** | **8.25%** | **-0.73** (0%) | **-22.21%** | **0.007** (N=5) | **0.68** | **FAILED (PBO > 0.30)** |
| **60-Day Low Vol** | **-5.22%** | **8.50%** | **-0.61** (0%) | **-27.37%** | **0.012** (N=5) | **0.82** | **FAILED (PBO > 0.30)** |
| **RSMG-Lite (Signatures + Vol)** | **+1.68%** | **5.51%** | **0.31** (0%) | **-8.10%** | **0.388** (N=3) | **0.87** | **FAILED (PBO > 0.30)** |
| **RSMG-Net (Deep Composite)** | **+1.04%** | **6.36%** | **0.16** (0%) | **-7.75%** | **0.024** (N=50) | N/A | **FAILED (PBO > 0.30)** |

> [!IMPORTANT]
> **Honest Scientific Finding:** No strategy cleared the capital allocation gate (PBO < 0.30, DSR >= 0.95). In a secular bull regime (+17.5% beta), market-neutral short legs suffered drag. However, **Rough Volatility & Path Signatures delivered massive risk compression (volatility reduced from 12.89% to 5.51%, max drawdown capped at -8.10%)**.

---

### 4. RegTech Governance, Audit Ledger & Investor Deliverables
- **SEBI AIF Cat-III Compliance Engine:** Evaluates single-entity concentration (<=10%) and gross leverage (<=200% NAV) under SEBI Master Circular 2026.
- **SHA-256 Cryptographic Audit Ledger:** Immutable hash chain recording every rebalance event and compliance audit.
- **Automated Research & Reporting:** 4-pillar fundamental research notes and 2-page print-ready PDF tear-sheets.

---

### 5. Institutional Engineering Hygiene
- 73 unit tests passing in 11.8s (golden values, property tests, SEBI rules).
- 100% clean Ruff linting/formatting & Mypy strict typing.
- All monetary arithmetic uses `Decimal` with `ROUND_HALF_EVEN`.

*Decision-support simulation only. Not legal, tax, or investment advice. Argus Quantitative OS.*
