| Model and device | Forward (ms per batch) | ETA step (ms per batch) | Time ratio | Peak memory forward / ETA (MB) | Memory ratio |
|---|---|---|---|---|---|
| ResNet-18, 32x32, T4 GPU, batch 64 | 5.1 | 16.0 | 3.1 | 57 / 176 | 3.1 |
| ResNet-50, 224x224, T4 GPU, batch 64 | 87.4 | 254.3 | 2.9 | 413 / 2876 | 7.0 |
| ResNet-18, 32x32, host CPU, batch 64 | 182.1 | 565.1 | 3.1 | n/m | n/m |
