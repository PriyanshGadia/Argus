# 🏛️ The Story of Argus: A Down-Up Architectural Blueprint
### *Explained for Everyone — From Ten-Year-Olds and Artists to Quantitative Engineers*

**Author:** Priyansh Gadia  
**Repository:** [github.com/PriyanshGadia/Argus](https://github.com/PriyanshGadia/Argus)  
**LaTeX Source:** [`docs/architecture_guide/main.tex`](main.tex) | **BibTeX:** [`docs/architecture_guide/references.bib`](references.bib)

---

## 🌊 Chapter 1: The Grand Story & The Three Deadly Traps

### 1.1 The Metaphor of the Noisy Ocean and the Clockwork City

> 🌊 **The Child and the Ocean:**
> Imagine standing on a cliff watching the ocean. On the surface, thousands of tiny waves splash around completely randomly. If you look at one tiny splash, you cannot guess where the next droplet will land. That chaotic surface is like the stock market on any given second—people arguing, tweeting, buying groceries, selling shares, or panicking over news.
>
> However, deep beneath those chaotic splashes, huge ocean currents move quietly. Tides rise and fall because of the moon. Cold underwater rivers flow from Antarctica to the equator. 
>
> **Argus** is like an ancient, hundred-eyed lighthouse built on that cliff. It does not try to guess which droplet of water will splash next. Instead, it measures the deep underwater currents, the temperature of the water, and the pull of the moon. And most importantly, it has a built-in rulebook and an honest clock: it never pretends it can predict the weather when the sea is too foggy.

In quantitative finance, people build computer programs that analyze billions of historical data points to invest millions of dollars. Unfortunately, many of these systems fail spectacularly in real life because their creators fall into **Three Deadly Traps**:

1. **The Magic Mirror Trap (Overfitting):** If you give a computer 10,000 knobs to turn and ask it to find a formula that made money in 2022, the computer will find one. But it didn't find a law of nature—it just memorized the noise, like a student who memorizes last year's exam answers and fails when one word changes (Bailey et al. 2014, López de Prado 2018).
2. **The Rogue Captain Trap (Regulatory Violation):** Laws exist to protect investors' capital. If a computer buys too much of one company or borrows too much leverage, it can crash the fund or violate SEBI / IT-Act regulations.
3. **The Silent Sphinx Trap (Black-Box ML):** Many modern AI models are opaque black boxes. They output numbers without explaining *why* in plain English. Institutional allocators will not trust capital to a machine that cannot explain its logic in terms of business fundamentals, cash flows, and risk factors.

---

### 1.2 The Five Constitutional Directives of Argus

1. **Never Fabricate a Result:** No synthetic backtest numbers or invented Sharpe ratios may ever be presented as real.
2. **The Anti-Overfitting Capital Gate:** No model touches capital without passing strict Deflated Sharpe Ratio ($DSR \ge 0.95$) and Probability of Backtest Overfitting ($PBO < 0.30$) gates.
3. **Money is Never a Float:** Currency is never represented as an IEEE 754 float. All monetary arithmetic uses `decimal.Decimal` with `ROUND_HALF_EVEN`.
4. **Always Cite the Law with Effective Dates:** Every regulatory rule must cite specific sections, circulars, and 90-day verification timestamps.
5. **Every Step Must Be Auditable:** Every trade and compliance check is permanently sealed into an immutable SHA-256 cryptographic hash chain.

---

## ⏳ Chapter 2: The Physics of Time & Data (`argus-core` & `argus-data`)

### 2.1 Why Money is Never a Float: The Baker's Breadcrumbs

> 🍞 **The Baker and the Microscopic Crumb:**
> If a baker slices a loaf of bread into 3 equal pieces, each piece is $1/3$. In regular computer math (called *floating point*), $1/3$ becomes `0.33333333333333331482...`. If you add those three slices back together, you get `0.9999999999999999`, not `1.0`! 
>
> In video games, losing a microscopic crumb does not matter. But in an investment fund managing ₹100,000,000 (10 Crore Rupees), losing tiny crumbs on every trade creates tax errors, reconciliation failures with custodian banks, and legal liability.

In `argus-core`, floating-point arithmetic is strictly prohibited for monetary values:
```python
# FORBIDDEN:
price = 2950.50
quantity = 100
total = price * quantity  # Float rounding error hazard!

# MANDATORY IN ARGUS:
from decimal import Decimal, ROUND_HALF_EVEN
price = Decimal("2950.50")
quantity = Decimal("100")
total = (price * quantity).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
```

---

### 2.2 Fractional Differentiation: The Fading Diary

To feed stock prices into machine learning models, series must be **stationary** (meaning their mean and variance do not explode to infinity over time). 

The traditional econometric approach was taking daily returns ($d=1$): $\Delta P_t = P_t - P_{t-1}$. But this erases all market memory—you know the asset moved $+1\%$ today, but not whether it is at an all-time high of ₹3,000 or recovering from a crash at ₹300.

> 📖 **The Diary with Fading Ink:**
> Imagine keeping a diary where yesterday's page is erased completely every night. You only know what happened today ($d=1$).
>
> Now imagine a magical diary where yesterday's page is 90% clear, last week's page is 50% clear, and last year's page is faintly readable. You preserve the long-term context, but recent events are sharpest. That is **Fractional Differentiation** ($d \in (0, 1)$).

Using the binomial expansion of the lag operator $(1-B)^d$:
$$(1-B)^d = \sum_{k=0}^{\infty} (-1)^k \binom{d}{k} B^k = 1 - d B + \frac{d(d-1)}{2!} B^2 - \dots$$
Argus solves for the optimal $d^* \approx 0.35 - 0.45$ that achieves Augmented Dickey-Fuller stationarity ($p < 0.05$) while preserving $>90\%$ of price memory (López de Prado 2018).

---

### 2.3 Triple-Barrier Labeling: The Three Stopwatches

Standard ML asks: *"Will the stock be higher 5 days from now?"*
If the stock drops 50% on Day 2 (hitting your stop-loss) and recovers on Day 5, a naive model calls it a winner, but in real trading, you went bankrupt on Day 2.

> ⏱️ **The Three Runners with Stopwatches:**
> 1. **Upper Barrier (Take-Profit):** $U_t = P_t (1 + c_{\text{top}} \sigma_t) \implies \text{Label } +1$.
> 2. **Lower Barrier (Stop-Loss):** $L_t = P_t (1 - c_{\text{bot}} \sigma_t) \implies \text{Label } -1$.
> 3. **Vertical Barrier (Time Expiry):** $T_{\text{max}} = t + \tau \implies \text{Label } 0$.

Whichever barrier is touched first defines the label.

---

### 2.4 Rough Volatility: Why Markets are Sandpaper, Not Silk

For 50 years, Black-Scholes and classical finance assumed volatility was a smooth Brownian motion with Hurst parameter $H = 0.5$. In 2018, Gatheral, Jaisson, and Rosenbaum analyzed high-frequency order books and proved that **volatility is rough** ($H \approx 0.10 - 0.15$).

> 🪵 **Silk vs. Sandpaper:**
> Smooth silk ($H = 0.5$) has gentle waves. Sandpaper ($H = 0.1$) is full of microscopic, jagged teeth. When volatility is rough, extreme spikes happen much faster than classical models predict, but they also pull back rapidly in sub-diffusive mean-reversion.

Argus estimates roughness using the Generalized Hurst Exponent (GHE):
$$\mathbb{E}\left[ |\log \sigma_{t+\tau} - \log \sigma_t|^q \right] \propto \tau^{q H(q)}$$

---

### 2.5 Lead-Lag Path Signatures: The Signature of a Drawing

> ✍️ **Recognizing Your Friend's Signature:**
> If your friend signs their name, you can recognize it whether they sign fast, slow, large, or small, because you recognize the **order of loops, curves, and enclosed areas**.
>
> A stock's price and volume path through time is a continuous curve. The **Path Signature** turns that continuous curve into a coordinate-free list of geometric numbers (length, area, twist) that captures the exact geometric shape of the price-volume movement (Lyons 1998, Chevyrev & Kalsi 2016).

Level 2 terms compute the **Lévy Area**:
$$\mathbb{A}^{i,j} = \frac{1}{2} \int (X_t^i dX_t^j - X_t^j dX_t^i)$$
which measures the geometric area enclosed between price and volume to detect accumulation vs distribution.

---

## 🧠 Chapter 3: The Alpha Brain (`argus-alpha`)

### 3.1 RSMG-Net: Deep Neural Composite Architecture

1. **Path Signature Encoder:** Encodes rolling price-volume trajectories into Level-2 signature tensors.
2. **Selective State Space (Mamba-3):** 
   > 🕵️ **The Detective with a Dynamic Notepad:**
   > A Transformer tries to hold 1,000 hours of video in memory at once ($\mathcal{O}(T^2)$). Mamba dynamically decides what to write in its notebook and what to ignore, processing continuous streams in linear time $\mathcal{O}(T)$ with constant memory (Gu & Dao 2023).
3. **Heterogeneous Graph Attention (GAT):** Models inter-company connections across Sector classifications, Supply Chain relationships, and rolling Covariance graphs (Veličković et al. 2018).
4. **Mixture of Regime Experts (MoE):** Routes inputs through specialized sub-networks trained for calm bull markets vs volatile turbulence.

---

### 3.2 RSMG-Lite: Why the Simple Tree Won on Small Data

When evaluated across 48 NIFTY equities over 3 years, deep neural capacity overfitted due to small sample size. **RSMG-Lite** (HistGradientBoosting on flattened signature and rough-vol features) delivered superior stability:
- **Feature Attribution:** Rough Volatility ($40.4\%$), Fractional Diff ($26.8\%$), Path Signatures ($19.2\%$), Momentum ($13.6\%$).
- **Performance:** $+1.68\%$ net annualized return, **$5.51\%$ volatility (vs $12.89\%$ benchmark)**, and max drawdown capped at **$-8.10\%$**.

---

### 3.3 The Anti-Overfitting Gate: Deflated Sharpe Ratio & PBO

If you test $N=50$ strategy configurations, the best backtest will look great by pure luck. The **Deflated Sharpe Ratio (DSR)** penalizes for multiple testing (Bailey & López de Prado 2014):
$$\text{DSR} = \Phi\left( \frac{(\widehat{\text{SR}} - \text{SR}^*) \sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{\text{SR}} + \frac{\hat{\gamma}_4 - 1}{4} \widehat{\text{SR}}^2}} \right)$$
where $\text{SR}^*$ incorporates the expected maximum Sharpe under $N$ trials.

---

## ⚖️ Chapter 4: The Balancing Scales (`argus-portfolio`)

### 4.1 Hierarchical Risk Parity: The Family Tree of Risk

Classical Markowitz Mean-Variance Optimization inverts a covariance matrix $\Sigma^{-1}$, which causes massive instability when assets are correlated.

> 🌳 **The Family Tree:**
> Instead of comparing 50 children at once, you group siblings into families, and families into neighborhoods. To allocate resources, you split between Family A and Family B based on total family risk, and each family splits internally. HRP never inverts a matrix! (López de Prado 2016).

1. **Tree Clustering:** Distance $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$ with single-linkage clustering.
2. **Quasi-Diagonalization:** Reorganizes covariance matrix rows/columns to cluster correlated assets along the diagonal.
3. **Recursive Bisection:** Allocates capital down the dendrogram tree inversely proportional to sub-cluster variance.

---

### 4.2 Meta-Gated Kelly Sizing

Calculates mathematically optimal capital fraction:
$$f^* = \frac{\mu - R_f}{\sigma^2}$$
gated by the probability that the meta-labeling model predicts a true trade, and clipped at $\le 9.5\%$ to enforce SEBI's $10\%$ statutory limit.

---

## 🛡️ Chapter 5: The Law, The Seal & The Voice (`argus-sentinel`)

### 5.1 SEBI Master Circular 2026 as Versioned Living Software
Encodes 31 consolidated SEBI circulars and the Income Tax Act 2025 into typed records with 90-day verification timers.

### 5.2 The Cryptographic Audit Ledger: Digital Wax Seal
Every rebalance event is hashed into an immutable SHA-256 chain:
$$H_t = \text{SHA-256}\left( H_{t-1} \parallel \text{CanonicalJSON}(e_t) \parallel \text{HMAC}_{\text{secret}}(e_t) \right)$$
If any historical record is modified by even 1 cent, the entire subsequent chain breaks immediately.

### 5.3 Automated 4-Pillar Equity Research & Tear-Sheets
- **Pillars:** (1) Fundamentals & Business Quality, (2) Valuation Multiples vs Sector Bands, (3) Operational Catalysts, (4) Downside Risks.
- **Reporting:** 2-page print-ready binary PDFs via ReportLab with zero native C-dependencies.

---

## 📚 Chapter 6: The Master Bibliography & Reading List

1. **Marcos López de Prado (2018):** *Advances in Financial Machine Learning*, Wiley.
2. **Marcos López de Prado (2020):** *Machine Learning for Asset Managers*, Cambridge University Press.
3. **David H. Bailey & Marcos López de Prado (2014):** *The Deflated Sharpe Ratio*, Journal of Financial Econometrics.
4. **David H. Bailey et al. (2014):** *Pseudo-Mathematics and Financial Charlatanism*, Notices of the AMS.
5. **Jim Gatheral, Thibault Jaisson, Mathieu Rosenbaum (2018):** *Volatility is Rough*, Quantitative Finance.
6. **Terry Lyons (1998):** *Differential Equations Driven by Rough Paths*, Revista Matemática Iberoamericana.
7. **Ilya Chevyrev & Andrey Kormilitzin (2016):** *A Primer on the Signature Method in Machine Learning*, arXiv:1603.03788.
8. **Albert Gu & Tri Dao (2023):** *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, arXiv:2312.00752.
9. **Petar Veličković et al. (2018):** *Graph Attention Networks*, ICLR.
10. **Shihao Gu, Bryan Kelly, Dacheng Xiu (2020):** *Empirical Asset Pricing via Machine Learning*, Review of Financial Studies.
11. **Attilio Meucci (2008):** *Fully Flexible Views: Theory and Practice*, Risk.
12. **Robert Almgren & Neil Chriss (2000):** *Optimal Execution of Portfolio Transactions*, Journal of Risk.
13. **John L. Kelly Jr. (1956):** *A New Interpretation of Information Rate*, Bell System Technical Journal.
14. **SEBI (June 2026):** *Master Circular for Alternative Investment Funds (AIFs)*.
15. **Ministry of Finance (2025):** *Income Tax Act, 2025 (India)*.
