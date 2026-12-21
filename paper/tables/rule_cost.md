| Rule | Threshold cost (us per image) | State kept between batches |
|---|---|---|
| split CP | 0.0 | 0.0 KiB (1 threshold) |
| ECP / EACP (batch entropy quantile) | 1.1 | 0.0 KiB (none between batches) |
| QTC (window max-prob quantile) | 1.5 | 54.3 KiB (W max-probs + sorted calibration scores) |
| DCR (window mean confidence + MLP) | 0.1 | 37.3 KiB (W max-probs + MLP (8,513 weights)) |
| CHR- (window histogram + MLP) | 0.6 | 41.8 KiB (W max-probs + MLP (9,665 weights)) |
| Weighted CP (logistic domain classifier, refit every 4 batches) | 6.9 | 320.7 KiB (W feature rows + 2,048 calibration rows) |
| RTC-FC (six window statistics + linear map, margin) | 7.0 | 88.1 KiB (W x 22 floats (top-20 probs, entropy, max-prob) + 19 coefficients) |
