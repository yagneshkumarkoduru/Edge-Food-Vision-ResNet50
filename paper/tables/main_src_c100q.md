c100q, source model, protocol B, mean +/- sd over 3 seeds

| Method | Source | Mean cov. | Mean set size | Worst-condition cov. | Conditions >= 0.90 (%) | Size at matched worst-condition cov. |
|---|---|---|---|---|---|---|
| Split CP | -- | 0.663 +/- 0.001 | 2.99 +/- 0.02 | 0.148 +/- 0.020 | 0 +/- 0 | n/r |
| ECP (k=2) | [kasa2025adapting] | 0.786 +/- 0.003 | 8.39 +/- 0.13 | 0.282 +/- 0.049 | 28 +/- 2 | n/r |
| ECP, k tuned | [kasa2025adapting] | 0.886 +/- 0.004 | 22.34 +/- 0.42 | 0.458 +/- 0.065 | 71 +/- 0 | n/r |
| Weighted CP | [tibshirani2019conformal] | 0.723 +/- 0.004 | 4.92 +/- 0.20 | 0.220 +/- 0.026 | 0 +/- 0 | n/r |
| QTC | [yilmaz2022testtime] | 0.924 +/- 0.010 | 33.44 +/- 3.16 | 0.867 +/- 0.023 | 87 +/- 7 | 39.32 +/- 3.00 |
| CHR- | [yilmaz2022testtime] | 0.882 +/- 0.013 | 28.46 +/- 2.78 | 0.677 +/- 0.138 | 47 +/- 5 | n/r |
| DCR | [yilmaz2022testtime] | 0.871 +/- 0.014 | 21.29 +/- 2.31 | 0.475 +/- 0.092 | 45 +/- 14 | n/r |
| SAC-CP | [salvador2021frustratingly] | 0.880 +/- 0.008 | 27.10 +/- 2.65 | 0.509 +/- 0.126 | 45 +/- 7 | n/r |
| Regressor, no margin | ablation | 0.901 +/- 0.009 | 27.13 +/- 1.37 | 0.628 +/- 0.041 | 67 +/- 4 | n/r |
| Pinball regressor (RTC) | ablation | 0.974 +/- 0.017 | 61.61 +/- 18.08 | 0.825 +/- 0.074 | 96 +/- 3 | 71.39 +/- 8.13 |
| **RTC-FC (ours)** | this work | 1.000 +/- 0.000 | 100.00 +/- 0.00 | 1.000 +/- 0.000 | 100 +/- 0 | n/r |
| ACI (test labels online) | [gibbs2021adaptive] | 0.900 +/- 0.000 | 36.54 +/- 0.60 | 0.900 +/- 0.000 | -- | 37.02 +/- 0.57 |
| DtACI (test labels online) | [gibbs2024conformal] | 0.902 +/- 0.001 | 26.68 +/- 0.41 | 0.895 +/- 0.000 | 27 +/- 1 | 28.01 +/- 0.39 |
| Oracle (test labels) | reference | 0.900 +/- 0.000 | 24.95 +/- 0.24 | 0.900 +/- 0.000 | -- | 25.70 +/- 0.25 |
