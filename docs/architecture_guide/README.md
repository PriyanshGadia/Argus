# 🏛️ The Complete Architecture of Argus
### *A Down-Up Mathematical, Algorithmic, and Code-Level Blueprint*

**Author:** Priyansh Gadia  
**Repository:** [github.com/PriyanshGadia/Argus](https://github.com/PriyanshGadia/Argus)  
**LaTeX Source:** [`docs/architecture_guide/main.tex`](main.tex) | **BibTeX:** [`docs/architecture_guide/references.bib`](references.bib)  
**Local PDF Library:** [`docs/research/papers/`](../research/papers/) (19 Full-Text Seminal Papers)

---

## 🌊 Chapter 1: The Grand Philosophy & Constitutional Governance

### 1.1 The Ocean, The Lighthouse, and The Three Deadly Traps
> 🌊 **Metaphor:** Imagine standing upon a jagged cliff overlooking an infinite ocean. On the surface, millions of tiny white droplets and foam bubbles splash around unpredictably. If you watch a single drop of spray, you cannot guess where the next droplet will land. That chaotic surface is the stock market on any given millisecond—millions of people reacting to rumors, tweets, breakfast coffee, panic, and greed.
>
> Deep beneath those chaotic waves, however, massive underwater currents flow quietly. The gravity of the moon pulls the tides. Deep Antarctic thermal currents travel across thousands of kilometers.
>
> **Argus** is named after *Argus Panoptes*—the mythological Greek giant with one hundred all-seeing eyes. Argus does not try to guess which droplet of foam will splash next. Instead, Argus uses mathematical physics, geometry, and strict regulatory law to measure the deep ocean currents, calculate the true risk of sea storms, and verify every action with an unbreakable digital wax seal.

Quantitative trading failures almost always stem from **The Three Deadly Traps**:
1. **The Magic Mirror Trap (Backtest Overfitting):** Memorizing historical noise rather than economic truth (Bailey et al. 2014).
2. **The Rogue Captain Trap (Regulatory & Concentration Breach):** Violating statutory concentration or leverage caps (SEBI AIF Cat-III limits).
3. **The Silent Sphinx Trap (Black-Box Explainability Gap):** Inability of deep learning models to produce plain-English fundamental business justifications.

---

### 1.2 The 5 Constitutional Rules: `AGENTS.md`
1. **Never Fabricate a Result:** Stubs or explicit errors are returned if real data is missing.
2. **The Anti-Overfitting Capital Gate:** Models must clear $DSR \ge 0.95$ and $PBO < 0.30$ before capital allocation.
3. **Money is Never an IEEE 754 Float:** All monetary arithmetic uses `decimal.Decimal` with `ROUND_HALF_EVEN`.
4. **Every Regulatory Rule Must Be Versioned & Timestamped:** Rules include legal section citations and 90-day re-verification timers.
5. **Immutable Cryptographic Audit Trail:** Every rebalance is hashed into an immutable SHA-256 HMAC chain.

---

## ⚙️ Chapter 2: Layer 0 — The Core Kernel (`packages/argus-core`)

- **`argus_core/config.py`:** Master configuration using Pydantic Settings (`ARGUS_` env prefix), TimescaleDB URI, Redis caching URI, and the `LIVE_TRADING_ENABLED=False` safety interlock.
- **`argus_core/database.py`:** Asynchronous database engine using SQLAlchemy 2.0 and `asyncpg` connected to TimescaleDB hypertables.
- **`argus_core/models.py`:** Canonical domain models:
  - `AuditLedgerModel`: Relational ledger for sequence indices, previous hashes $H_{t-1}$, current hashes $H_t$, and HMAC signatures.
  - `PortfolioPositionModel`: Institutional position tracker with exact `Decimal` quantities and prices.
  - `RegulatoryRuleModel`: Structured rulebook metadata for compliance tracking.

---

## ⏳ Chapter 3: Layer 1 — The Physics of Time & Data (`packages/argus-data`)

### 3.1 `features/fractional_diff.py`: The Fading Diary
- **Problem:** Daily returns ($d=1$) make data stationary but destroy all historical memory.
- **Solution:** Binomial expansion of the lag operator $(1-B)^d = \sum_{k=0}^\infty (-1)^k \binom{d}{k} B^k$.
- **Implementation:** `get_weights_ffd` and `fractional_diff_ffd` find optimal $d^* \approx 0.35 - 0.45$, preserving $>90\%$ memory while passing ADF stationarity tests ($p < 0.05$).

### 3.2 `features/labeling.py`: The Three Stopwatches
- **Triple-Barrier Labeling:** Sets dynamic upper ceiling $U_t = P_t(1 + c_{\text{top}}\sigma_t)$, lower floor $L_t = P_t(1 - c_{\text{bot}}\sigma_t)$, and vertical time limit $T_{\text{max}} = t + \tau$.
- **Meta-Labeling:** Primary model predicts direction ($s_t \in \{-1, +1\}$); Secondary model predicts probability of trade success $P(z_t = 1)$ to dynamically size positions.

### 3.3 `features/rough_vol.py`: Silk vs. Sandpaper
- **Generalized Hurst Exponent (GHE):** $\mathbb{E}[|\log \sigma_{t+\tau} - \log \sigma_t|^q] \approx C_q \tau^{q H(q)}$.
- **Finding:** Financial volatility is rough ($H \approx 0.10 - 0.15 < 0.5$), exhibiting sub-diffusive mean-reversion (Gatheral et al. 2018).

### 3.4 `features/path_signatures.py`: Geometric Path Signatures
- **Iterated Path Integrals:** $S(X)^k_{0,T} = \int_{0 < u_1 < \dots < u_k < T} dX_{u_1}^{i_1} \dots dX_{u_k}^{i_k}$.
- **Lévy Area:** $\mathbb{A}^{i,j} = \frac{1}{2} \int (X_t^i dX_t^j - X_t^j dX_t^i)$ detects price-volume accumulation and distribution geometries in linear time via Chen's Identity.

### 3.5 `validation/cpcv.py`: The Honest Time Machine
- **Combinatorial Purged Cross-Validation:** Partitions $N$ chronological groups into $\binom{N}{k}$ combinations with event-purging and post-test embargo buffers to eliminate lookahead leakage.

### 3.6 `validation/dsr.py` & `pbo.py`: Statistical Truth Mirrors
- **Deflated Sharpe Ratio (DSR):** Multiple-testing correction accounting for trial count $N$, skewness $\hat{\gamma}_3$, and kurtosis $\hat{\gamma}_4$.
- **CSCV PBO:** Combinatorial Symmetric Cross-Validation computing probability that optimal in-sample strategy ranks in the bottom half out-of-sample.

---

## 🧠 Chapter 4: Layer 2 — The Alpha Brain (`packages/argus-alpha`)

### 4.1 `models/rsmg_net.py`: Composite Deep Architecture
1. **Path Signature Tensor Encoder:** Converts continuous price-volume streams into Level-2 signature tensors.
2. **Selective State Spaces (Mamba-3):** $\mathcal{O}(T)$ linear-time recurrence with input-dependent selection $\Delta_t, B_t, C_t$ (Gu & Dao 2023).
3. **Heterogeneous Graph Attention (GAT):** Multi-head attention across Sector, Supply Chain, and Correlation graphs.
4. **Mixture of Regime Experts (MoE):** Top-2 gated routing between calm and volatile market regimes.

### 4.2 `models/rsmg_lite.py`: Tabular GBDT
- Tabular `HistGradientBoostingRegressor` trained on flattened signatures, Hurst exponents, and FFD series. Avoids neural capacity overfitting on small sample universes ($+1.68\%$ net return, $5.51\%$ volatility).

### 4.3 `models/canonical.py`: Control Baselines
- 12-1M Momentum (Jegadeesh & Titman 1993), 5-Day Reversal (Lehmann 1990), 60-Day Low-Volatility Anomaly (Baker et al. 2011), and AQR TSMOM.

---

## ⚖️ Chapter 5: Layer 3 — Portfolio Construction (`packages/argus-portfolio`)

### 5.1 `hrp.py`: Hierarchical Risk Parity
- **Tree Clustering:** Distance $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$.
- **Quasi-Diagonalization:** Groups correlated assets along the covariance diagonal.
- **Recursive Bisection:** Allocates risk inversely proportional to sub-cluster variance without matrix inversion $\Sigma^{-1}$.

### 5.2 `kelly.py`: Meta-Gated Position Sizing
- Continuous Kelly sizing $f^*_i = \frac{\mu_i - R_f}{\sigma_i^2} \cdot P(\text{Meta Model True})$, capped at $\le 9.5\%$ to guarantee SEBI $10\%$ concentration compliance.

### 5.3 `entropy_pooling.py`: Meucci Entropy Pooling
- Minimizes Kullback-Leibler relative entropy $\sum q_j \ln(q_j / p_j)$ to incorporate subjective views without distorting baseline joint distributions.

### 5.4 `execution.py`: Optimal Execution
- Almgren-Chriss discrete trajectory minimization under temporary and permanent market impact; Avellaneda-Stoikov limit order book inventory skewing.

---

## 🛡️ Chapter 6: Layer 4 — RegTech Governance (`packages/argus-sentinel`)

- **`rules/sebi_cat3.py`:** SEBI Master Circular (June 2026) engine (10% single-entity concentration, 200% gross leverage ceiling, 90-day verification timers).
- **`audit/ledger.py`:** Cryptographic SHA-256 HMAC hash chain: $H_t = \text{SHA-256}(H_{t-1} \parallel \text{CanonicalJSON}(e_t) \parallel \text{HMAC}_K(e_t))$.
- **`research/generator.py`:** 4-Pillar Equity Research generator (Fundamentals, Valuation vs Sector Bands, Catalysts, Risks) backed by real accounting data (`data/fundamental_metrics.json`).
- **`reports/tearsheet.py`:** Pure-Python ReportLab 2-page institutional PDF tear-sheet generator (`docs/investor_tearsheet.pdf`).

---

## 🖥️ Chapter 7: Layer 5 — Visual Cockpit & Scripts

- **`apps/dashboard/app.py`:** 5-Tab interactive Streamlit portal (Executive NAV, HRP Allocations, SEBI Audit Seals, Research Hub, Tear-Sheet PDF export).
- **`scripts/run_end_to_end_demo.py`:** Front-to-back orchestrated pipeline.
- **`scripts/submit_brain_alphas.py` & `scripts/submit_numerai_predictions.py`:** Live tournament pipelines.
- **`scripts/generate_case_study_pdf.py`:** Executive 1-page case study deliverable (`docs/Argus_Executive_Case_Study.pdf`).

---

## 📚 Chapter 8: The Master Research Library (19 Local PDFs)

All 19 seminal papers and monographs are downloaded and verified in [`docs/research/papers/`](../research/papers/):

| Category | Paper Title | Authors | Year | Local File |
| :--- | :--- | :--- | :---: | :--- |
| **Anti-Overfitting** | Pseudo-Mathematics and Financial Charlatanism | Bailey et al. | 2014 | [`Bailey_2014_Pseudo_Mathematics...pdf`](../research/papers/Bailey_2014_Pseudo_Mathematics_and_Financial_Charlatanism.pdf) |
| **Anti-Overfitting** | The Deflated Sharpe Ratio | Bailey & López de Prado | 2014 | [`Bailey_LopezDePrado_2014_Deflated_Sharpe_Ratio.pdf`](../research/papers/Bailey_LopezDePrado_2014_Deflated_Sharpe_Ratio.pdf) |
| **Anti-Overfitting** | The Probability of Backtest Overfitting | Bailey et al. | 2015 | [`Bailey_2015_Probability_of_Backtest_Overfitting.pdf`](../research/papers/Bailey_2015_Probability_of_Backtest_Overfitting.pdf) |
| **Rough Volatility** | Volatility is Rough | Gatheral et al. | 2018 | [`Gatheral_Jaisson_Rosenbaum_2018_Volatility_is_Rough.pdf`](../research/papers/Gatheral_Jaisson_Rosenbaum_2018_Volatility_is_Rough.pdf) |
| **Rough Volatility** | Pricing Under Rough Volatility | Bayer, Friz, Gatheral | 2016 | [`Bayer_Friz_Gatheral_2016_Pricing_Under_Rough_Volatility.pdf`](../research/papers/Bayer_Friz_Gatheral_2016_Pricing_Under_Rough_Volatility.pdf) |
| **Signatures** | A Primer on the Signature Method in ML | Chevyrev & Kormilitzin | 2016 | [`Chevyrev_Kormilitzin_2016_Primer_on_Signature_Method.pdf`](../research/papers/Chevyrev_Kormilitzin_2016_Primer_on_Signature_Method.pdf) |
| **Signatures** | Rough Paths, Signatures & Functions on Streams | Lyons | 2014 | [`Lyons_2014_Rough_Paths_Signatures_Modelling_Streams.pdf`](../research/papers/Lyons_2014_Rough_Paths_Signatures_Modelling_Streams.pdf) |
| **Mamba** | Mamba: Linear-Time Selective State Spaces | Gu & Dao | 2023 | [`Gu_Dao_2023_Mamba_Selective_State_Spaces.pdf`](../research/papers/Gu_Dao_2023_Mamba_Selective_State_Spaces.pdf) |
| **GNNs** | Graph Attention Networks (GAT) | Veličković et al. | 2018 | [`Velickovic_2018_Graph_Attention_Networks.pdf`](../research/papers/Velickovic_2018_Graph_Attention_Networks.pdf) |
| **Asset Pricing** | Empirical Asset Pricing via Machine Learning | Gu, Kelly, Xiu | 2020 | [`Gu_Kelly_Xiu_2020_Empirical_Asset_Pricing_via_ML.pdf`](../research/papers/Gu_Kelly_Xiu_2020_Empirical_Asset_Pricing_via_ML.pdf) |
| **Baselines** | Returns to Buying Winners and Selling Losers | Jegadeesh & Titman | 1993 | [`Jegadeesh_Titman_1993_Returns_to_Buying_Winners_and_Selling_Losers.pdf`](../research/papers/Jegadeesh_Titman_1993_Returns_to_Buying_Winners_and_Selling_Losers.pdf) |
| **Baselines** | Fads, Martingales, and Market Efficiency | Lehmann | 1990 | [`Lehmann_1990_Fads_Martingales_and_Market_Efficiency.pdf`](../research/papers/Lehmann_1990_Fads_Martingales_and_Market_Efficiency.pdf) |
| **Baselines** | Benchmarks as Limits to Arbitrage (Low-Vol) | Baker, Bradley, Wurgler | 2011 | [`Baker_Bradley_Wurgler_2011_Low_Volatility_Anomaly.pdf`](../research/papers/Baker_Bradley_Wurgler_2011_Low_Volatility_Anomaly.pdf) |
| **Portfolio** | Building Diversified Portfolios (HRP) | López de Prado | 2016 | [`LopezDePrado_2016_Hierarchical_Risk_Parity.pdf`](../research/papers/LopezDePrado_2016_Hierarchical_Risk_Parity.pdf) |
| **Portfolio** | Fully Flexible Views: Theory and Practice | Meucci | 2008 | [`Meucci_2008_Fully_Flexible_Views_Theory_and_Practice.pdf`](../research/papers/Meucci_2008_Fully_Flexible_Views_Theory_and_Practice.pdf) |
| **Portfolio** | A New Interpretation of Information Rate | Kelly | 1956 | [`Kelly_1956_A_New_Interpretation_of_Information_Rate.pdf`](../research/papers/Kelly_1956_A_New_Interpretation_of_Information_Rate.pdf) |
| **Execution** | Optimal Execution of Portfolio Transactions | Almgren & Chriss | 2000 | [`Almgren_Chriss_2000_Optimal_Execution_of_Portfolio_Transactions.pdf`](../research/papers/Almgren_Chriss_2000_Optimal_Execution_of_Portfolio_Transactions.pdf) |
| **Execution** | High-Frequency Trading in a Limit Order Book | Avellaneda & Stoikov | 2008 | [`Avellaneda_Stoikov_2008_HFT_in_Limit_Order_Book.pdf`](../research/papers/Avellaneda_Stoikov_2008_HFT_in_Limit_Order_Book.pdf) |
| **Governance** | Model Cards for Model Reporting | Mitchell et al. | 2019 | [`Mitchell_2019_Model_Cards_for_Model_Reporting.pdf`](../research/papers/Mitchell_2019_Model_Cards_for_Model_Reporting.pdf) |
