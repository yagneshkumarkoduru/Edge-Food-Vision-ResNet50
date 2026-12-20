vit, ETA-adapted logits, protocol B, mean +/- sd over 3 seeds

| Method | Source | Mean cov. | Mean set size | Worst-condition cov. | Conditions >= 0.90 (%) | Size at matched worst-condition cov. |
|---|---|---|---|---|---|---|
| ETA + split CP | -- | 0.658 +/- 0.002 | 1.97 +/- 0.06 | 0.158 +/- 0.022 | 0 +/- 1 | n/r |
| EACP (k=2) | [kasa2025adapting] | 0.967 +/- 0.002 | 27.60 +/- 0.34 | 0.791 +/- 0.025 | 96 +/- 2 | 41.36 +/- 2.88 |
| EACP, k tuned | [kasa2025adapting] | 0.967 +/- 0.002 | 27.60 +/- 0.34 | 0.791 +/- 0.025 | 96 +/- 2 | 41.36 +/- 2.88 |
| QTC | [yilmaz2022testtime] | 0.946 +/- 0.000 | 31.72 +/- 0.50 | 0.903 +/- 0.005 | 100 +/- 1 | 32.03 +/- 0.82 |
| CHR- | [yilmaz2022testtime] | 0.893 +/- 0.001 | 15.94 +/- 0.59 | 0.642 +/- 0.242 | 45 +/- 16 | 30.02 +/- 7.82 |
| DCR | [yilmaz2022testtime] | 0.896 +/- 0.006 | 15.54 +/- 1.24 | 0.732 +/- 0.015 | 45 +/- 21 | 27.77 +/- 0.21 |
| SAC-CP | [salvador2021frustratingly] | 0.897 +/- 0.005 | 15.85 +/- 0.98 | 0.752 +/- 0.011 | 50 +/- 18 | 27.10 +/- 1.54 |
| Regressor, no margin | ablation | 0.902 +/- 0.003 | 16.20 +/- 0.87 | 0.788 +/- 0.014 | 60 +/- 16 | 24.62 +/- 0.32 |
| Pinball regressor (RTC) | ablation | 0.919 +/- 0.005 | 19.05 +/- 0.38 | 0.834 +/- 0.002 | 88 +/- 9 | 24.49 +/- 0.60 |
| **RTC-FC (ours)** | this work | 0.958 +/- 0.002 | 26.82 +/- 0.57 | 0.926 +/- 0.004 | 100 +/- 0 | 24.62 +/- 0.32 |
| Oracle (test labels) | reference | 0.900 +/- 0.000 | 14.63 +/- 0.37 | 0.900 +/- 0.000 | -- | 15.87 +/- 0.38 |
