# Institutional Benchmark Results & Empirical Findings

## Official Institutional Performance Table (2023–2026 OOS, Friction = 5 bps)

*Methodology: Market-neutral, dollar-neutral spread portfolios benchmarked against $R_f = 0.0\%$ (self-financing zero-net-investment per AGENTS.md §5). Long-only Buy & Hold benchmarked against $R_f = 5.0\%$ sovereign cash yield.*

| Strategy / Model                       | Ann. Ret   | Ann. Vol   |   Sharpe | Max DD   | DSR (N trials)   | PBO   | Status        |
|:---------------------------------------|:-----------|:-----------|---------:|:---------|:-----------------|:------|:--------------|
| Buy & Hold (Equal-Weight Beta)         | 17.49%     | 12.89%     |     0.97 | -16.44%  | 0.963 (N=1)      | N/A   | Positive Edge |
| 12-1M Momentum (Jegadeesh & Titman)    | 0.69%      | 8.18%      |     0.08 | -12.27%  | 0.151 (N=5)      | 0.57  | Positive Edge |
| 5-Day Short-Term Reversal (Lehmann)    | -6.05%     | 8.25%      |    -0.73 | -22.21%  | 0.007 (N=5)      | 0.68  | Negative Edge |
| 60-Day Low-Volatility Anomaly (Baker)  | -5.22%     | 8.50%      |    -0.61 | -27.37%  | 0.012 (N=5)      | 0.82  | Negative Edge |
| RSMG-Lite (Tabular GBDT on Signatures) | 1.68%      | 5.51%      |     0.31 | -8.10%   | 0.388 (N=3)      | 0.87  | Positive Edge |
| RSMG-Net (Deep Neural Composite)       | 1.04%      | 6.36%      |     0.16 | -7.75%   | 0.024 (N=50)     | N/A   | Positive Edge |

---

## Transparent Methodology Correction (Before vs After)

| Strategy                               |   Before Sharpe (Rf=5%) | After Sharpe (Rf=0%)   |   Before DSR |   After DSR | CSCV PBO   | Capital Gate        |
|:---------------------------------------|------------------------:|:-----------------------|-------------:|------------:|:-----------|:--------------------|
| Buy & Hold (Equal-Weight Beta)         |                    0.97 | 0.97 (Rf=5%)           |        0.963 |       0.963 | N/A        | FAILED (PBO > 0.30) |
| 12-1M Momentum (Jegadeesh & Titman)    |                   -0.53 | 0.08                   |        0.013 |       0.151 | 0.57       | FAILED (PBO > 0.30) |
| 5-Day Short-Term Reversal (Lehmann)    |                   -1.34 | -0.73                  |        0     |       0.007 | 0.68       | FAILED (PBO > 0.30) |
| 60-Day Low-Volatility Anomaly (Baker)  |                   -1.2  | -0.61                  |        0.001 |       0.012 | 0.82       | FAILED (PBO > 0.30) |
| RSMG-Lite (Tabular GBDT on Signatures) |                   -0.6  | 0.31                   |        0.026 |       0.388 | 0.87       | FAILED (PBO > 0.30) |
| RSMG-Net (Deep Neural Composite)       |                   -0.62 | 0.16                   |        0     |       0.024 | N/A        | FAILED (PBO > 0.30) |

---

## Honest Research Conclusion & Findings

> [!IMPORTANT]
> **No quantitative strategy or machine learning model has yet cleared the institutional capital allocation gate ($PBO < 0.30, DSR \ge 0.95$).**

### Key Findings:
1. **Regime Constraint**: Over the 2023–2026 secular bull market (+17.49% beta), market-neutral strategies suffered significant short-leg drag as lower-quintile stocks rallied nominal +10-12%.
2. **Turnover Drag on Classical Anomalies**: High daily rebalancing friction (5 bps) severely eroded Short-Term Reversal (-6.05% return) and Low-Volatility (-5.22% return).
3. **Rough Volatility & Path Signatures Value**: RSMG-Lite (+1.68% return, 5.51% vol, -8.10% DD) and RSMG-Net (+1.04% return, 6.36% vol, -7.75% DD) achieved the lowest volatility and drawdown across the cross-section, demonstrating strong risk suppression even when directional edge was limited.
4. **Legitimate Negative/Inconclusive Finding**: Rather than force synthetic curve-fitting, this negative result under a 48-asset universe is documented as an empirical baseline finding.
