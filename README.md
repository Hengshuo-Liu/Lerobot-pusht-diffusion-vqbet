\# Diffusion Policy vs VQ-BeT on PushT, on a 6 GB laptop GPU



I trained and evaluated two imitation-learning policies, \*\*Diffusion Policy\*\* and \*\*VQ-BeT\*\*, on the PushT task with \[LeRobot](https://github.com/huggingface/lerobot) 0.7.0. All training and evaluation ran on one \*\*RTX 4050 Laptop GPU (6 GB)\*\* under Windows.



The project covers three areas:



\- \*\*Comparison:\*\* Diffusion Policy vs VQ-BeT, measured on the same 500 seeds.

\- \*\*Speed:\*\* DDIM sampling makes Diffusion Policy inference 10x faster.

\- \*\*Training on 6 GB:\*\* fused Adam, the real cost of EMA, and how much results change between two training runs.



| Diffusion Policy, success | Diffusion Policy, failure | VQ-BeT, success | VQ-BeT, failure |

|---|---|---|---|

| !\[](results/gifs/diffusion\_success.gif) | !\[](results/gifs/diffusion\_failure.gif) | !\[](results/gifs/vqbet\_success.gif) | !\[](results/gifs/vqbet\_failure.gif) |



\## Main results



Evaluation setup:



\- 500 episodes, seeds 1000–1499, the same seeds for every model.

\- An episode succeeds when the T block covers at least 95% of the target area.

\- The 95% CI is a Wilson interval.



| Model | Training steps | Success (500 ep) | 95% CI | Inference time per action chunk |

|---|---|---|---|---|

| Official `lerobot/diffusion\_pusht` (on my seeds) | 200k | 59.4% | 55.0–63.6% | – |

| \*\*My Diffusion Policy, DDPM 100 steps\*\* | 50k | \*\*59.0%\*\* | 54.6–63.2% | 4747 ms |

| My Diffusion Policy, \*\*DDIM 10 steps\*\* | 50k | 57.0% | 52.6–61.3% | \*\*465 ms (10.2x faster)\*\* |

| My VQ-BeT | 20k VQ-VAE + 50k policy | 57.8% | 53.4–62.1% | – |

| My Diffusion Policy, run 2 (fused Adam + EMA), EMA weights | 50k | 51.6% | 47.2–56.0% | – |



Inference time is measured at batch 1 for one chunk of 8 actions on the laptop GPU. Compare the ratios between settings, not the absolute numbers: the laptop's temperature changes the absolute times.



!\[Training curves](results/success\_curve.png)



\## Findings



\### 1. 50k training steps match the official 200k-step model



\- Under the same evaluation, my model scores 59.0% and the official model 59.4%.

\- Paired test on the same seeds (exact McNemar): 104 episodes succeed only with my model and 106 only with the official one, p = 0.95.

\- The official model card reports 65.4%, but that number comes from a different evaluation setup. Evaluated on my seeds, the official model scores 59.4%.



\### 2. Diffusion and VQ-BeT have the same success rate but fail in different ways



\- Success: 59.0% vs 57.8%, p = 0.73, so there is no real difference.

\- The failures look very different (chart below):

&#x20; - Diffusion failures are mostly near misses: about 84% of episodes reach 90% coverage, but only 59% reach 95%.

&#x20; - VQ-BeT is more "all or nothing": only 71% of episodes reach 90% coverage, and 32 of its 211 failures stay near zero coverage (Diffusion: 3 of 203).

\- VQ-BeT is cheaper to run: evaluation took 2.1 s per episode vs 5.5 s for Diffusion with DDPM 100.



!\[Coverage thresholds](results/threshold\_curve.png)



| Model | coverage ≥ 80% | ≥ 85% | ≥ 90% | ≥ 95% (official success) |

|---|---|---|---|---|

| Official Diffusion | 87.2% | 86.8% | 84.6% | 59.4% |

| My Diffusion, run 1 | 87.2% | 86.6% | 84.0% | 59.0% |

| My Diffusion, run 1, DDIM 10 | 85.4% | 84.6% | 81.4% | 57.0% |

| My Diffusion, run 2 (EMA) | 87.8% | 87.4% | 83.8% | 51.6% |

| VQ-BeT | 74.2% | 73.0% | 71.4% | 57.8% |



All Diffusion models perform almost the same up to 90% coverage. They differ only in the last 5%.



\### 3. DDIM: 10x faster inference with no significant loss



\- Same checkpoint, with the scheduler swapped from DDPM to DDIM at test time; no retraining.

\- Time per action chunk:

&#x20; - DDPM 100 steps: 4747 ms

&#x20; - DDIM 20 steps: 930 ms (5.1x faster)

&#x20; - DDIM 10 steps: 465 ms (10.2x faster)

\- Success drops from 59.0% to 57.0%. This is not significant (p = 0.53).

\- The robot executes 8 actions at 10 Hz, so each new chunk must be ready within 0.8 s. \*\*Only DDIM 10 meets this real-time budget\*\* on this GPU.



!\[DDIM trade-off](results/ddim\_tradeoff.png)



\### 4. GPU memory: fused Adam helps, EMA does not fit on 6 GB



The Diffusion model has 263M parameters, and one fp32 copy of them is 0.98 GiB.



| Setting | Peak memory | Time per training step |

|---|---|---|

| Default Adam (foreach) | 4.98 GiB | 0.32 s |

| \*\*Fused Adam\*\* | \*\*4.37 GiB\*\* | \*\*0.20 s (1.5x faster)\*\* |

| Fused Adam + EMA | 5.36 GiB | 0.40–1.2 s |



\- \*\*Default Adam\*\* keeps about 5 weight-sized copies on the GPU: the weights, gradients, Adam m and v, and (my inference) one temporary created during the optimizer step.

\- \*\*Fused Adam:\*\*

&#x20; - LeRobot's training preset overwrites optimizer flags given on the command line.

&#x20; - To turn on `fused=true`, I disabled the preset and set the same values by hand: lr, betas, weight decay and scheduler.

\- \*\*EMA\*\* adds one more fp32 copy, about +1 GiB. This pushes the run past the card's dedicated memory into Windows shared GPU memory.

&#x20; - Training steps became 2–6x slower than fused Adam alone.

&#x20; - The evaluations during training slowed from about 7 s to 37 s per episode.

&#x20; - The same checkpoint, evaluated later in a fresh process, took 4.1 s per episode.



\### 5. EMA gave no gain, and a second training run scored 8 points lower



\*\*EMA vs raw weights, same run:\*\*

\- 51.6% vs 51.2%, p = 0.95.

\- A likely reason: the cosine learning-rate schedule already decays to almost zero at the end of training, so averaging the weights adds little.



\*\*Run 1 vs run 2:\*\*

\- Same recipe; the only change is fused Adam, which is mathematically the same algorithm.

\- Run 1 scored 59.0% and run 2 scored 51.2%, and this gap is significant (p = 0.011).

\- Small numeric differences grow over 50k steps, so the effect is like changing the random seed.



\*\*Lessons:\*\*

\- The variance between training runs (about 8 points) is larger than most of the method differences above, so one run per setting is not enough to rank methods.

\- A 50-episode evaluation is also misleading. Run 1 showed 68% at 50k steps with 50 episodes, but 59.0% with 500 episodes.



\## Limitations



\- \*\*Few runs:\*\* one training run per method (two for Diffusion), because each run takes 5–10 hours on this laptop.

\- \*\*Shorter training:\*\* 50k steps instead of the official 200k.

\- \*\*VQ-BeT learning rate:\*\*

&#x20; - LeRobot's VQ-BeT scheduler computes cosine progress over policy steps divided by total steps.

&#x20; - So my 70k-step run ends at 19% of the peak learning rate instead of near zero.

&#x20; - I found no command-line fix.

\- \*\*VQ-BeT config:\*\* LeRobot 0.7.0's VQ-BeT defaults differ in some places from the official config.

\- \*\*Run 1 vs run 2:\*\* they differ in both fused Adam and EMA. The EMA comparison is clean (same run), but the gap between the two runs cannot be fully separated from randomness.



\## How to reproduce



Environment:

\- Python 3.12, PyTorch 2.14.1 (CUDA 12.6), `pip install "lerobot\[diffusion]"`.

\- On Windows, add `--eval.use\_async\_envs=false` to every command.



\*\*Diffusion Policy (run 1):\*\*

```

lerobot-train --policy.type=diffusion --policy.horizon=16 --policy.n\_action\_steps=8 "--policy.crop\_shape=\[84,84]" --policy.use\_group\_norm=true --policy.pretrained\_backbone\_weights=null --dataset.repo\_id=lerobot/pusht --env.type=pusht --batch\_size=64 --steps=50000 --save\_freq=25000 --env\_eval\_freq=10000 --eval.n\_episodes=50 --eval.batch\_size=50 --eval.use\_async\_envs=false --policy.device=cuda --policy.push\_to\_hub=false --output\_dir=outputs/train/diffusion\_pusht

```



\*\*Diffusion Policy with fused Adam + EMA (run 2):\*\*

```

lerobot-train --policy.type=diffusion --policy.horizon=16 --policy.n\_action\_steps=8 "--policy.crop\_shape=\[84,84]" --policy.use\_group\_norm=true --policy.pretrained\_backbone\_weights=null --use\_policy\_training\_preset=false --optimizer.type=adam --optimizer.lr=0.0001 "--optimizer.betas=\[0.95,0.999]" --optimizer.weight\_decay=0.000001 --optimizer.fused=true --scheduler.type=diffuser --scheduler.num\_warmup\_steps=500 --ema.type=warmup --dataset.repo\_id=lerobot/pusht --env.type=pusht --batch\_size=64 --steps=50000 --save\_freq=25000 --env\_eval\_freq=10000 --eval.n\_episodes=50 --eval.batch\_size=50 --eval.use\_async\_envs=false --policy.device=cuda --policy.push\_to\_hub=false --output\_dir=outputs/train/diffusion\_pusht\_ema

```



\*\*VQ-BeT:\*\*

```

lerobot-train --policy.type=vqbet --policy.use\_group\_norm=true --policy.pretrained\_backbone\_weights=null --dataset.repo\_id=lerobot/pusht --env.type=pusht --batch\_size=64 --steps=70000 --save\_freq=10000 --env\_eval\_freq=10000 --eval.n\_episodes=50 --eval.batch\_size=50 --eval.use\_async\_envs=false --policy.device=cuda --policy.push\_to\_hub=false --output\_dir=outputs/train/vqbet\_pusht

```



\*\*500-episode evaluation:\*\*

\- For DDIM, add `--policy.noise\_scheduler\_type=DDIM --policy.num\_inference\_steps=10`.

```

lerobot-eval --policy.path=outputs/train/diffusion\_pusht/checkpoints/050000/pretrained\_model --env.type=pusht --eval.n\_episodes=500 --eval.batch\_size=50 --eval.use\_async\_envs=false --policy.device=cuda --output\_dir=outputs/eval/my\_diffusion\_50k

```



\*\*Helper scripts:\*\*

\- `run\_log.py`: saves the console output to a log file. LeRobot prints the evaluations during training only to the console.

\- `bench\_latency.py`: measures inference time per action chunk.

\- `summarize.py`: builds `results/results.md` and the charts. It also computes the Wilson intervals, the coverage-threshold table and the paired McNemar tests.

\- `make\_gifs.py`: turns evaluation videos into the GIFs above.



The full numbers are in \[results/results.md](results/results.md).

