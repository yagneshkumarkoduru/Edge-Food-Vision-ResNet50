| Method | Runs: every condition >= 0.90 | Runs: vacuous (all classes) | Runs: some condition < 0.90 | Food ResNet-50 + ETA | Food ResNet-50 | Food ViT-B/16 + ETA | Food ViT-B/16 | CIFAR ResNet-18 + ETA | CIFAR ResNet-18 | CIFAR ResNet-18 INT8 | Mean set size / oracle (non-vacuous runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Split CP | 0 | 0 | 21 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0.14 |
| ECP / EACP, k=2 | 0 | 0 | 21 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0.98 |
| ECP / EACP, k tuned | 9 | 0 | 12 | 3/3 | 3/3 | 0/3 | 0/3 | 3/3 | 0/3 | 0/3 | 1.72 |
| Weighted CP | 0 | 0 | 12 | -- | 0/3 | -- | 0/3 | -- | 0/3 | 0/3 | 0.27 |
| QTC | 8 | 0 | 13 | 0/3 | 0/3 | 2/3 | 3/3 | 3/3 | 0/3 | 0/3 | 2.20 |
| CHR- | 0 | 0 | 21 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1.20 |
| DCR | 0 | 0 | 21 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1.00 |
| SAC-CP | 0 | 0 | 21 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1.12 |
| Regressor, no margin | 0 | 0 | 21 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1.08 |
| Pinball regressor (RTC) | 1 | 0 | 20 | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1.69 |
| **RTC-FC (ours)** | 14 | 6 | 1 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 0/3 (3 vac.) | 0/3 (3 vac.) | 2.08 |
