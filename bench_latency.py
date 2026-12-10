# bench_latency.py - time one Diffusion Policy inference (one chunk of actions, batch size 1)
# for DDPM 100 steps vs DDIM 20 / 10 steps. Saves results/latency.json.
# The settings are timed in turns over several rounds, so if the laptop gets slower or faster
# during the test, all settings are affected the same way.
# Usage: python bench_latency.py outputs/train/diffusion_pusht/checkpoints/050000/pretrained_model
import json
import os
import statistics
import sys
import time

import torch

from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # import first: registers the config
from lerobot.configs.policies import PreTrainedConfig

SETTINGS = [("DDPM", 100), ("DDIM", 20), ("DDIM", 10)]
N_WARMUP = 5
ROUNDS = 6
RUNS_PER_ROUND = 5


def load_policy(path, scheduler, steps, device):
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.noise_scheduler_type = scheduler
    cfg.num_inference_steps = steps
    cfg.device = device
    return DiffusionPolicy.from_pretrained(path, config=cfg)


def make_batch(cfg, device):
    # random inputs are fine here: the amount of computation does not depend on the values
    batch = {key: torch.rand(1, *ft.shape, device=device) for key, ft in cfg.image_features.items()}
    if cfg.robot_state_feature is not None:
        batch["observation.state"] = torch.rand(1, *cfg.robot_state_feature.shape, device=device)
    return batch


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_once(policy, batch, device):
    policy.reset()  # empty the action queue, so every call runs the full denoising loop
    sync(device)
    t0 = time.perf_counter()
    policy.select_action(batch)
    sync(device)
    return (time.perf_counter() - t0) * 1000


def main():
    if len(sys.argv) < 2:
        print("Usage: python bench_latency.py PATH_TO_pretrained_model")
        return 1
    path = sys.argv[1]
    if not os.path.isfile(os.path.join(path, "model.safetensors")):
        print(f"model.safetensors not found in: {os.path.abspath(path)}")
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__}, device: {device}")
    names = [f"{scheduler} {steps}" for scheduler, steps in SETTINGS]
    policies = {}
    for (scheduler, steps), name in zip(SETTINGS, names):
        print(f"Loading {name} ...", flush=True)
        policies[name] = load_policy(path, scheduler, steps, device)
    batch = make_batch(policies[names[0]].config, device)
    for name in names:
        for _ in range(N_WARMUP):
            time_once(policies[name], batch, device)
    times = {name: [] for name in names}
    for r in range(ROUNDS):
        order = names if r % 2 == 0 else names[::-1]
        for name in order:
            for _ in range(RUNS_PER_ROUND):
                times[name].append(time_once(policies[name], batch, device))
        recent = [f"{n} {statistics.median(times[n][-RUNS_PER_ROUND:]):.0f} ms" for n in names]
        print(f"round {r + 1}/{ROUNDS}: " + ", ".join(recent), flush=True)
    rows = []
    for name in names:
        n_act = policies[name].config.n_action_steps
        rows.append({"setting": name, "latency_ms": statistics.median(times[name]), "n_action_steps": n_act})
    for r in rows:
        r["speedup"] = rows[0]["latency_ms"] / r["latency_ms"]
        print(f"{r['setting']:>9}: {r['latency_ms']:7.1f} ms per inference, {r['speedup']:.1f}x faster than DDPM 100")
    os.makedirs("results", exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    with open(os.path.join("results", "latency.json"), "w", encoding="utf-8") as f:
        json.dump({"device": gpu, "batch_size": 1, "rows": rows}, f, indent=2)
    print("Saved results/latency.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())