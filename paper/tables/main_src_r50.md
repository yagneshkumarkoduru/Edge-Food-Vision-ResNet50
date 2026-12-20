r50, source model, protocol B, mean +/- sd over 3 seeds

| Method | Source | Mean cov. | Mean set size | Worst-condition cov. | Conditions >= 0.90 (%) | Size at matched worst-condition cov. |
|---|---|---|---|---|---|---|
| Split CP | -- | 0.438 +/- 0.008 | 0.94 +/- 0.07 | 0.000 +/- 0.000 | 0 +/- 1 | n/r |
| ECP (k=2) | [kasa2025adapting] | 0.726 +/- 0.005 | 12.17 +/- 0.12 | 0.281 +/- 0.019 | 32 +/- 2 | 66.19 +/- 3.99 |
| ECP, k tuned | [kasa2025adapting] | 0.979 +/- 0.004 | 63.38 +/- 0.53 | 0.912 +/- 0.013 | 100 +/- 0 | 61.26 +/- 1.61 |
| Weighted CP | [tibshirani2019conformal] | 0.626 +/- 0.014 | 8.48 +/- 1.11 | 0.190 +/- 0.002 | 1 +/- 1 | n/r |
| QTC | [yilmaz2022testtime] | 0.921 +/- 0.016 | 42.53 +/- 4.12 | 0.793 +/- 0.041 | 58 +/- 17 | 52.86 +/- 2.08 |
| CHR- | [yilmaz2022testtime] | 0.857 +/- 0.036 | 36.51 +/- 3.53 | 0.205 +/- 0.243 | 53 +/- 8 | 66.21 +/- 9.15 (2/3) |
| DCR | [yilmaz2022testtime] | 0.893 +/- 0.026 | 35.78 +/- 4.35 | 0.757 +/- 0.094 | 57 +/- 13 | 49.34 +/- 2.17 |
| SAC-CP | [salvador2021frustratingly] | 0.898 +/- 0.005 | 36.90 +/- 1.16 | 0.747 +/- 0.089 | 60 +/- 3 | 51.63 +/- 3.88 |
| Regressor, no margin | ablation | 0.894 +/- 0.020 | 34.70 +/- 2.42 | 0.693 +/- 0.075 | 59 +/- 14 | 53.08 +/- 2.02 |
| Pinball regressor (RTC) | ablation | 0.933 +/- 0.009 | 42.22 +/- 1.65 | 0.812 +/- 0.046 | 88 +/- 3 | 52.04 +/- 2.56 |
| **RTC-FC (ours)** | this work | 0.972 +/- 0.018 | 57.00 +/- 11.02 | 0.920 +/- 0.058 | 99 +/- 2 | 53.08 +/- 2.02 |
| ACI (test labels online) | [gibbs2021adaptive] | 0.900 +/- 0.000 | 53.35 +/- 0.56 | 0.900 +/- 0.000 | -- | 53.85 +/- 0.53 |
| DtACI (test labels online) | [gibbs2024conformal] | 0.916 +/- 0.001 | 41.49 +/- 0.71 | 0.896 +/- 0.001 | 64 +/- 2 | 42.58 +/- 0.68 |
| Oracle (test labels) | reference | 0.900 +/- 0.000 | 35.24 +/- 0.47 | 0.900 +/- 0.000 | -- | 36.81 +/- 0.52 |
