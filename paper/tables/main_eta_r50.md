r50, ETA-adapted logits, protocol B, mean +/- sd over 3 seeds

| Method | Source | Mean cov. | Mean set size | Worst-condition cov. | Conditions >= 0.90 (%) | Size at matched worst-condition cov. |
|---|---|---|---|---|---|---|
| ETA + split CP | -- | 0.650 +/- 0.008 | 0.95 +/- 0.03 | 0.059 +/- 0.005 | 1 +/- 2 | n/r |
| EACP (k=2) | [kasa2025adapting] | 0.942 +/- 0.005 | 11.05 +/- 0.87 | 0.810 +/- 0.013 | 87 +/- 2 | 16.70 +/- 0.30 |
| EACP, k tuned | [kasa2025adapting] | 0.977 +/- 0.002 | 23.08 +/- 1.40 | 0.952 +/- 0.009 | 100 +/- 0 | 16.05 +/- 1.24 |
| QTC | [yilmaz2022testtime] | 0.960 +/- 0.008 | 40.63 +/- 4.47 | 0.892 +/- 0.004 | 90 +/- 4 | 42.31 +/- 3.66 |
| CHR- | [yilmaz2022testtime] | 0.894 +/- 0.012 | 10.01 +/- 1.77 | 0.786 +/- 0.079 | 47 +/- 30 | 16.08 +/- 1.74 |
| DCR | [yilmaz2022testtime] | 0.901 +/- 0.004 | 9.51 +/- 0.52 | 0.839 +/- 0.003 | 60 +/- 16 | 14.10 +/- 1.13 |
| SAC-CP | [salvador2021frustratingly] | 0.906 +/- 0.007 | 11.39 +/- 0.53 | 0.851 +/- 0.021 | 66 +/- 21 | 15.25 +/- 1.29 |
| Regressor, no margin | ablation | 0.903 +/- 0.007 | 9.40 +/- 0.47 | 0.863 +/- 0.034 | 73 +/- 14 | 13.30 +/- 1.35 |
| Pinball regressor (RTC) | ablation | 0.938 +/- 0.001 | 17.27 +/- 1.74 | 0.900 +/- 0.004 | 99 +/- 1 | 18.15 +/- 2.24 |
| **RTC-FC (ours)** | this work | 0.954 +/- 0.003 | 19.72 +/- 0.40 | 0.929 +/- 0.004 | 100 +/- 0 | 13.30 +/- 1.35 |
| Oracle (test labels) | reference | 0.900 +/- 0.000 | 9.01 +/- 0.25 | 0.900 +/- 0.000 | -- | 10.05 +/- 0.27 |
