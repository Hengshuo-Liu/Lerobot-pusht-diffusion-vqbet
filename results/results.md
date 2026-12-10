# PushT results

## Training-time evaluation (50 episodes per point)

| Run | Total steps | Policy steps | Success | 95% CI | Avg max reward | Train loss |
|---|---|---|---|---|---|---|
| Diffusion | 10k | 10k | 4% | 1.1-13.5% | 0.579 | 0.033 |
| Diffusion | 20k | 20k | 30% | 19.1-43.8% | 0.843 | 0.026 |
| Diffusion | 30k | 30k | 52% | 38.5-65.2% | 0.913 | 0.019 |
| Diffusion | 40k | 40k | 38% | 25.9-51.8% | 0.883 | 0.015 |
| Diffusion | 50k | 50k | 68% | 54.2-79.2% | 0.978 | 0.012 |
| Diffusion + EMA | 10k | 10k | 2% | 0.4-10.5% | 0.669 | 0.033 |
| Diffusion + EMA | 20k | 20k | 36% | 24.1-49.9% | 0.850 | 0.026 |
| Diffusion + EMA | 30k | 30k | 46% | 33.0-59.6% | 0.889 | 0.019 |
| Diffusion + EMA | 40k | 40k | 64% | 50.1-75.9% | 0.942 | 0.015 |
| Diffusion + EMA | 50k | 50k | 44% | 31.2-57.7% | 0.950 | 0.012 |
| VQ-BeT | 10k | 0 (VQ-VAE phase) | 0% | 0.0-7.1% | 0.077 | 0.063 |
| VQ-BeT | 20k | 0 (VQ-VAE phase) | 0% | 0.0-7.1% | 0.102 | 0.063 |
| VQ-BeT | 30k | 10k | 8% | 3.2-18.8% | 0.601 | 515.925 |
| VQ-BeT | 40k | 20k | 40% | 27.6-53.8% | 0.796 | 373.895 |
| VQ-BeT | 50k | 30k | 52% | 38.5-65.2% | 0.922 | 291.356 |
| VQ-BeT | 60k | 40k | 48% | 34.8-61.5% | 0.732 | 230.403 |
| VQ-BeT | 70k | 50k | 56% | 42.3-68.8% | 0.803 | 186.663 |

## Final evaluation (500 episodes, same seeds)

| Model | Success | 95% CI | Avg max reward | Eval time per episode |
|---|---|---|---|---|
| Diffusion 50k, DDPM 100 steps | 59.0% (295/500) | 54.6-63.2% | 0.941 | 5.48 s |
| Official lerobot/diffusion_pusht | 59.4% (297/500) | 55.0-63.6% | 0.939 | 5.85 s |
| Diffusion 50k, DDIM 20 steps | 57.0% (285/500) | 52.6-61.3% | 0.944 | 3.11 s |
| Diffusion 50k, DDIM 10 steps | 57.0% (285/500) | 52.6-61.3% | 0.927 | 2.84 s |
| Diffusion + EMA 50k, raw weights | 51.2% (256/500) | 46.8-55.6% | 0.944 | 4.13 s |
| Diffusion + EMA 50k, EMA weights | 51.6% (258/500) | 47.2-56.0% | 0.947 | 4.06 s |
| VQ-BeT 70k (20k VQ-VAE + 50k policy) | 57.8% (289/500) | 53.4-62.1% | 0.834 | 2.11 s |

## Success at different coverage thresholds (500 episodes)

Official success = coverage >= 95%. Lower lines show how many episodes got close.

| Model | coverage >= 80% | coverage >= 85% | coverage >= 90% | coverage >= 95% |
|---|---|---|---|---|
| Official Diffusion | 87.2% | 86.8% | 84.6% | 59.4% |
| Run 1, DDPM 100 | 87.2% | 86.6% | 84.0% | 59.0% |
| Run 1, DDIM 10 | 85.4% | 84.6% | 81.4% | 57.0% |
| Run 2, EMA weights | 87.8% | 87.4% | 83.8% | 51.6% |
| VQ-BeT 70k | 74.2% | 73.0% | 71.4% | 57.8% |

## Paired comparison on the same 500 seeds (exact McNemar test)

| A vs B | Successes | Only A succeeds | Only B succeeds | p-value |
|---|---|---|---|---|
| EMA weights vs Raw weights (same run) | 258 vs 256 | 105 | 103 | 0.945 |
| Diffusion run 1 vs Diffusion run 2 (raw) | 295 vs 256 | 131 | 92 | 0.011 |
| Diffusion run 1 vs Official Diffusion | 295 vs 297 | 104 | 106 | 0.945 |
| Diffusion run 1 vs VQ-BeT 70k | 295 vs 289 | 111 | 105 | 0.734 |
| DDPM 100 vs DDIM 10 | 295 vs 285 | 108 | 98 | 0.531 |
| Diffusion run 2 (EMA) vs Official Diffusion | 258 vs 297 | 78 | 117 | 0.006 |

## Inference latency (batch 1, one chunk of 8 actions, NVIDIA GeForce RTX 4050 Laptop GPU)

| Setting | Latency | Speedup |
|---|---|---|
| DDPM 100 steps | 4747.3 ms | 1.0x |
| DDIM 20 steps | 929.6 ms | 5.1x |
| DDIM 10 steps | 464.7 ms | 10.2x |
