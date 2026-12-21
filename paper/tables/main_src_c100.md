c100, source model, protocol B, mean +/- sd over 3 seeds

| Method | Source | Mean cov. | Mean set size | Worst-condition cov. | Conditions >= 0.90 (%) | Size at matched worst-condition cov. |
|---|---|---|---|---|---|---|
| Split CP | -- | 0.662 +/- 0.002 | 2.95 +/- 0.04 | 0.147 +/- 0.019 | 0 +/- 0 | n/r |
| ECP (k=2) | [kasa2025adapting] | 0.786 +/- 0.003 | 8.33 +/- 0.14 | 0.281 +/- 0.048 | 28 +/- 0 | n/r |
| ECP, k tuned | [kasa2025adapting] | 0.886 +/- 0.004 | 22.37 +/- 0.32 | 0.457 +/- 0.063 | 71 +/- 1 | n/r |
| Weighted CP | [tibshirani2019conformal] | 0.725 +/- 0.005 | 4.96 +/- 0.21 | 0.225 +/- 0.023 | 0 +/- 0 | n/r |
| QTC | [yilmaz2022testtime] | 0.923 +/- 0.015 | 33.60 +/- 3.88 | 0.861 +/- 0.045 | 88 +/- 13 | 41.30 +/- 6.80 |
| CHR- | [yilmaz2022testtime] | 0.878 +/- 0.016 | 27.84 +/- 3.19 | 0.635 +/- 0.136 | 48 +/- 13 | n/r |
| DCR | [yilmaz2022testtime] | 0.868 +/- 0.018 | 20.64 +/- 2.17 | 0.475 +/- 0.090 | 42 +/- 13 | n/r |
| SAC-CP | [salvador2021frustratingly] | 0.881 +/- 0.015 | 27.44 +/- 4.29 | 0.514 +/- 0.133 | 48 +/- 10 | n/r |
| Regressor, no margin | ablation | 0.899 +/- 0.012 | 26.74 +/- 1.76 | 0.623 +/- 0.038 | 69 +/- 11 | n/r |
| Pinball regressor (RTC) | ablation | 0.968 +/- 0.024 | 58.96 +/- 21.03 | 0.810 +/- 0.092 | 95 +/- 4 | 74.35 +/- 9.94 (2/3) |
| **RTC-FC (ours)** | this work | 1.000 +/- 0.000 | 100.00 +/- 0.00 | 1.000 +/- 0.000 | 100 +/- 0 | n/r |
| ACI (test labels online) | [gibbs2021adaptive] | 0.900 +/- 0.000 | 36.40 +/- 0.43 | 0.900 +/- 0.000 | -- | 36.87 +/- 0.41 |
| DtACI (test labels online) | [gibbs2024conformal] | 0.902 +/- 0.001 | 26.60 +/- 0.30 | 0.895 +/- 0.000 | 27 +/- 1 | 27.94 +/- 0.27 |
| Oracle (test labels) | reference | 0.900 +/- 0.000 | 24.91 +/- 0.17 | 0.900 +/- 0.000 | -- | 25.66 +/- 0.17 |
