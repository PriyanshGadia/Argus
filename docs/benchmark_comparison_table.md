| Strategy / Model                       | Ann. Ret   | Ann. Vol   |   Sharpe | Max DD   | DSR (N trials)   | PBO   | Status        |
|:---------------------------------------|:-----------|:-----------|---------:|:---------|:-----------------|:------|:--------------|
| Buy & Hold (Equal-Weight Beta)         | 17.49%     | 12.89%     |     0.97 | -16.44%  | 0.994 (N=1)      | N/A   | Positive Edge |
| 12-1M Momentum (Jegadeesh & Titman)    | 0.69%      | 8.18%      |    -0.53 | -12.27%  | 0.151 (N=5)      | 0.57  | Positive Edge |
| 5-Day Short-Term Reversal (Lehmann)    | -6.05%     | 8.25%      |    -1.34 | -22.21%  | 0.007 (N=5)      | 0.68  | Negative Edge |
| 60-Day Low-Volatility Anomaly (Baker)  | -5.22%     | 8.50%      |    -1.2  | -27.37%  | 0.012 (N=5)      | 0.82  | Negative Edge |
| RSMG-Lite (Tabular GBDT on Signatures) | 1.68%      | 5.51%      |    -0.6  | -8.10%   | 0.388 (N=3)      | 0.87  | Positive Edge |
| RSMG-Net (Deep Neural Composite)       | 1.04%      | 6.36%      |    -0.62 | -7.75%   | 0.024 (N=50)     | N/A   | Positive Edge |