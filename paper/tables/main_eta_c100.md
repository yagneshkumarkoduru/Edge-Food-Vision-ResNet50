c100, ETA-adapted logits, protocol B, mean +/- sd over 3 seeds

| Method | Source | Mean cov. | Mean set size | Worst-condition cov. | Conditions >= 0.90 (%) | Size at matched worst-condition cov. |
|---|---|---|---|---|---|---|
| ETA + split CP | -- | 0.815 +/- 0.002 | 2.53 +/- 0.02 | 0.620 +/- 0.003 | 0 +/- 0 | n/r |
| EACP (k=2) | [kasa2025adapting] | 0.899 +/- 0.002 | 5.89 +/- 0.04 | 0.815 +/- 0.002 | 59 +/- 2 | 11.82 +/- 0.31 |
| EACP, k tuned | [kasa2025adapting] | 0.954 +/- 0.002 | 14.19 +/- 0.12 | 0.935 +/- 0.001 | 100 +/- 0 | 9.60 +/- 0.08 |
| QTC | [yilmaz2022testtime] | 0.947 +/- 0.004 | 17.04 +/- 0.97 | 0.929 +/- 0.002 | 100 +/- 0 | 13.20 +/- 0.96 |
| CHR- | [yilmaz2022testtime] | 0.903 +/- 0.002 | 11.64 +/- 0.58 | 0.885 +/- 0.006 | 62 +/- 16 | 12.88 +/- 1.12 |
| DCR | [yilmaz2022testtime] | 0.899 +/- 0.003 | 7.04 +/- 0.29 | 0.877 +/- 0.005 | 45 +/- 21 | 9.30 +/- 0.14 |
| SAC-CP | [salvador2021frustratingly] | 0.901 +/- 0.004 | 7.59 +/- 0.33 | 0.879 +/- 0.006 | 47 +/- 25 | 9.60 +/- 0.07 |
| Regressor, no margin | ablation | 0.904 +/- 0.003 | 7.37 +/- 0.35 | 0.886 +/- 0.004 | 66 +/- 21 | 8.98 +/- 0.13 |
| Pinball regressor (RTC) | ablation | 0.911 +/- 0.002 | 8.01 +/- 0.23 | 0.893 +/- 0.002 | 95 +/- 2 | 8.84 +/- 0.20 |
| **RTC-FC (ours)** | this work | 0.966 +/- 0.001 | 19.01 +/- 0.74 | 0.956 +/- 0.000 | 100 +/- 0 | 8.98 +/- 0.13 |
| Oracle (test labels) | reference | 0.900 +/- 0.000 | 6.67 +/- 0.12 | 0.900 +/- 0.000 | -- | 7.03 +/- 0.12 |
