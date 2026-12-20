vit, source model, protocol B, mean +/- sd over 3 seeds

| Method | Source | Mean cov. | Mean set size | Worst-condition cov. | Conditions >= 0.90 (%) | Size at matched worst-condition cov. |
|---|---|---|---|---|---|---|
| Split CP | -- | 0.642 +/- 0.004 | 1.96 +/- 0.06 | 0.157 +/- 0.022 | 1 +/- 1 | n/r |
| ECP (k=2) | [kasa2025adapting] | 0.966 +/- 0.002 | 28.94 +/- 0.55 | 0.792 +/- 0.023 | 95 +/- 2 | 42.47 +/- 1.62 |
| ECP, k tuned | [kasa2025adapting] | 0.966 +/- 0.002 | 28.94 +/- 0.55 | 0.792 +/- 0.023 | 95 +/- 2 | 42.47 +/- 1.62 |
| Weighted CP | [tibshirani2019conformal] | 0.799 +/- 0.006 | 6.85 +/- 0.70 | 0.462 +/- 0.007 | 8 +/- 3 | 37.37 +/- 0.82 |
| QTC | [yilmaz2022testtime] | 0.952 +/- 0.001 | 35.37 +/- 0.66 | 0.909 +/- 0.006 | 100 +/- 0 | 34.67 +/- 1.57 |
| CHR- | [yilmaz2022testtime] | 0.900 +/- 0.005 | 18.22 +/- 1.19 | 0.653 +/- 0.256 | 58 +/- 17 | 31.36 +/- 8.88 |
| DCR | [yilmaz2022testtime] | 0.900 +/- 0.004 | 17.03 +/- 1.11 | 0.741 +/- 0.008 | 54 +/- 17 | 29.26 +/- 0.59 |
| SAC-CP | [salvador2021frustratingly] | 0.900 +/- 0.005 | 17.32 +/- 1.35 | 0.771 +/- 0.009 | 55 +/- 17 | 27.96 +/- 0.92 |
| Regressor, no margin | ablation | 0.904 +/- 0.003 | 17.50 +/- 1.23 | 0.788 +/- 0.012 | 64 +/- 12 | 26.68 +/- 0.59 |
| Pinball regressor (RTC) | ablation | 0.923 +/- 0.003 | 20.69 +/- 0.57 | 0.839 +/- 0.002 | 92 +/- 2 | 26.64 +/- 0.75 |
| **RTC-FC (ours)** | this work | 0.962 +/- 0.002 | 29.51 +/- 1.14 | 0.928 +/- 0.005 | 100 +/- 0 | 26.68 +/- 0.59 |
| ACI (test labels online) | [gibbs2021adaptive] | 0.900 +/- 0.000 | 32.59 +/- 0.47 | 0.900 +/- 0.000 | -- | 33.28 +/- 0.48 |
| DtACI (test labels online) | [gibbs2024conformal] | 0.903 +/- 0.001 | 19.26 +/- 0.84 | 0.893 +/- 0.003 | 44 +/- 4 | 20.86 +/- 1.12 |
| Oracle (test labels) | reference | 0.900 +/- 0.000 | 15.48 +/- 0.55 | 0.900 +/- 0.000 | -- | 16.80 +/- 0.57 |
