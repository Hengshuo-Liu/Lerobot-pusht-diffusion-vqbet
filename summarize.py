# summarize.py - collect all PushT results into results/results.md and three charts.
# Usage (in D:\lerobot_work, after "pip install matplotlib"): python summarize.py
import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

# The first Diffusion run has no log file, so its results are written here.
# step: (success %, CI low, CI high, avg max reward, train loss)
BASELINE = {
    10000: (4.0, 1.1, 13.5, 0.579, 0.033),
    20000: (30.0, 19.1, 43.8, 0.843, 0.026),
    30000: (52.0, 38.5, 65.2, 0.913, 0.019),
    40000: (38.0, 25.9, 51.8, 0.883, 0.015),
    50000: (68.0, 54.2, 79.2, 0.978, 0.012),
}
# (name, log file, steps that are not policy training). VQ-BeT trains only its VQ-VAE for 20k steps.
RUNS = [
    ("Diffusion", "logs/diffusion.txt", 0),
    ("Diffusion + EMA", "logs/diffusion_ema.txt", 0),
    ("VQ-BeT", "logs/vqbet.txt", 20000),
]
# (name in the table, lerobot-eval output folder)
FINAL = [
    ("Diffusion 50k, DDPM 100 steps", "outputs/eval/my_diffusion_50k"),
    ("Official lerobot/diffusion_pusht", "outputs/eval/official_500"),
    ("Diffusion 50k, DDIM 20 steps", "outputs/eval/ddim20"),
    ("Diffusion 50k, DDIM 10 steps", "outputs/eval/ddim10"),
    ("Diffusion 50k, DDIM 10, n_action_steps 4", "outputs/eval/nact4_ddim10"),
    ("Diffusion + EMA 50k, raw weights", "outputs/eval/ema_raw"),
    ("Diffusion + EMA 40k, EMA weights", "outputs/eval/ema_40k"),
    ("Diffusion + EMA 50k, EMA weights", "outputs/eval/ema"),
    ("Diffusion + EMA 50k, EMA weights, DDIM 10", "outputs/eval/ema_ddim10"),
    ("VQ-BeT 70k (20k VQ-VAE + 50k policy)", "outputs/eval/vqbet_70k"),
]
TRADEOFF = [("DDPM 100", "outputs/eval/my_diffusion_50k"),
            ("DDIM 20", "outputs/eval/ddim20"),
            ("DDIM 10", "outputs/eval/ddim10")]
# Reference lines on the training curve. Higher value first (its label goes above the line).
OFFICIAL = [("Official VQ-BeT (model card, 250k steps)", 63.8),
            ("Official Diffusion (our 500-episode eval)", 59.4)]
# Models in the coverage-threshold chart: (name, folder, color). Missing folders are skipped.
# Run 1 = first Diffusion training, Run 2 = the fused Adam + EMA training.
THRESH = [("Official Diffusion", "outputs/eval/official_500", "#8c8c8c"),
          ("Run 1, DDPM 100", "outputs/eval/my_diffusion_50k", "#257de0"),
          ("Run 1, DDIM 10", "outputs/eval/ddim10", "#7fb8f0"),
          ("Run 2, EMA weights", "outputs/eval/ema", "#9b59b6"),
          ("VQ-BeT 70k", "outputs/eval/vqbet_70k", "#f47230")]
COVERAGE = [0.80, 0.85, 0.90, 0.95]  # 0.95 is the official success line
# Paired comparisons on the same 500 seeds (exact McNemar test)
PAIRS = [("EMA weights", "outputs/eval/ema", "Raw weights (same run)", "outputs/eval/ema_raw"),
         ("Diffusion run 1", "outputs/eval/my_diffusion_50k", "Diffusion run 2 (raw)", "outputs/eval/ema_raw"),
         ("Diffusion run 1", "outputs/eval/my_diffusion_50k", "Official Diffusion", "outputs/eval/official_500"),
         ("Diffusion run 1", "outputs/eval/my_diffusion_50k", "VQ-BeT 70k", "outputs/eval/vqbet_70k"),
         ("DDPM 100", "outputs/eval/my_diffusion_50k", "DDIM 10", "outputs/eval/ddim10"),
         ("Diffusion run 2 (EMA)", "outputs/eval/ema", "Official Diffusion", "outputs/eval/official_500")]

COLORS = ["#257de0", "#f47230", "#00b894"]  # one fixed color per run: blue, orange, aqua
TEXT, TEXT2, GRID, AXIS, REF = "#191919", "#666666", "#e6e6e6", "#bdbdbd", "#8c8c8c"
OUT = "results"


def parse_log(path):
    # remove line breaks first, so it also works on logs that were copied from a narrow window
    flat = re.sub(r"[\r\n]", "", open(path, "rb").read().decode("utf-8", "replace"))
    frames = re.search(r"dataset\.num_frames=(\d+)", flat)
    batch = re.search(r"effective batch size: (\d+)", flat)
    losses = []
    if frames and batch:
        k = int(frames.group(1)) / int(batch.group(1))  # steps per epoch
        losses = [(float(e) * k, float(v)) for e, v in re.findall(r"epch:([\d.]+) loss:([\d.]+)", flat)]
    marks = [(m.start(), int(m.group(1))) for m in re.finditer(r"Eval policy at step (\d+)", flat)]
    points = {}
    for m in re.finditer(r"Suite overall aggregated: \{(.*?)'pc_success_ci95': \[([^\]]*)\]", flat):
        steps = [s for pos, s in marks if pos < m.start()]
        if not steps:
            continue
        step, head = steps[-1], m.group(1)
        pc = float(re.search(r"'pc_success': ([\d.]+)", head).group(1))
        amr = re.search(r"'avg_max_reward': ([\d.]+)", head)
        lo, hi = (float(x) for x in m.group(2).split(","))
        before = [v for s, v in losses if s <= step + 5]
        points[step] = (pc, lo, hi, float(amr.group(1)) if amr else math.nan, before[-1] if before else math.nan)
    return dict(sorted(points.items()))


def load_curves():
    curves = []
    for color, (name, log, shift) in enumerate(RUNS):
        pts = parse_log(log) if os.path.exists(log) else (BASELINE if name == "Diffusion" else {})
        if pts:
            curves.append((name, shift, pts, color))
        else:
            print(f"skip {name}: no eval results in {log}")
    return curves


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_eval(folder):
    info = read_json(os.path.join(folder, "eval_info.json"))
    return info["overall"] if info else None


def read_episodes(folder):
    # per-episode max reward and success, or None
    info = read_json(os.path.join(folder, "eval_info.json"))
    if not info or not info.get("per_task"):
        return None
    m = info["per_task"][0]["metrics"]
    if "max_rewards" not in m or "successes" not in m:
        return None
    return m["max_rewards"], m["successes"]


def coverage_rate(max_rewards, c):
    # reward = min(coverage / 0.95, 1), so "coverage >= c" means "reward >= c / 0.95"
    return 100 * sum(r * 0.95 >= c - 1e-6 for r in max_rewards) / len(max_rewards)


def mcnemar(a, b):
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


def num(v, fmt):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


def write_markdown(curves):
    md = ["# PushT results", "", "## Training-time evaluation (50 episodes per point)", "",
          "| Run | Total steps | Policy steps | Success | 95% CI | Avg max reward | Train loss |",
          "|---|---|---|---|---|---|---|"]
    for name, shift, pts, _ in curves:
        for s, (pc, lo, hi, amr, loss) in pts.items():
            policy = f"{(s - shift) // 1000}k" if s > shift else "0 (VQ-VAE phase)"
            md.append(f"| {name} | {s // 1000}k | {policy} | {pc:.0f}% | {lo:.1f}-{hi:.1f}% "
                      f"| {num(amr, '.3f')} | {num(loss, '.3f')} |")
    md += ["", "## Final evaluation (500 episodes, same seeds)", "",
           "| Model | Success | 95% CI | Avg max reward | Eval time per episode |", "|---|---|---|---|---|"]
    for name, folder in FINAL:
        o = read_eval(folder)
        if o:
            lo, hi = o["pc_success_ci95"]
            md.append(f"| {name} | {o['pc_success']:.1f}% ({o['n_success']}/{o['n_episodes']}) "
                      f"| {lo:.1f}-{hi:.1f}% | {o['avg_max_reward']:.3f} | {o['eval_ep_s']:.2f} s |")
    rows = [(name, read_episodes(folder)) for name, folder, _ in THRESH]
    rows = [(name, ep) for name, ep in rows if ep]
    if rows:
        md += ["", "## Success at different coverage thresholds (500 episodes)", "",
               "Official success = coverage >= 95%. Lower lines show how many episodes got close.", "",
               "| Model | " + " | ".join(f"coverage >= {c * 100:.0f}%" for c in COVERAGE) + " |",
               "|---" * (len(COVERAGE) + 1) + "|"]
        for name, (mr, _) in rows:
            md.append(f"| {name} | " + " | ".join(f"{coverage_rate(mr, c):.1f}%" for c in COVERAGE) + " |")
    pair_rows = []
    for na, fa, nb, fb in PAIRS:
        ea, eb = read_episodes(fa), read_episodes(fb)
        if ea and eb and len(ea[1]) == len(eb[1]):
            a, b, p = mcnemar(ea[1], eb[1])
            pair_rows.append(f"| {na} vs {nb} | {sum(ea[1])} vs {sum(eb[1])} | {a} | {b} | {p:.3f} |")
    if pair_rows:
        md += ["", "## Paired comparison on the same 500 seeds (exact McNemar test)", "",
               "| A vs B | Successes | Only A succeeds | Only B succeeds | p-value |", "|---|---|---|---|---|"]
        md += pair_rows
    lat = read_json(os.path.join(OUT, "latency.json"))
    if lat:
        n = lat["rows"][0]["n_action_steps"]
        md += ["", f"## Inference latency (batch 1, one chunk of {n} actions, {lat['device']})", "",
               "| Setting | Latency | Speedup |", "|---|---|---|"]
        for r in lat["rows"]:
            md.append(f"| {r['setting']} steps | {r['latency_ms']:.1f} ms | {r['speedup']:.1f}x |")
    with open(os.path.join(OUT, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Saved results/results.md")


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0, pad=5)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def titles(fig, title, subtitle):
    fig.text(0.08, 0.95, title, fontsize=11, color=TEXT, weight="bold")
    fig.text(0.08, 0.905, subtitle, fontsize=7.5, color=TEXT2)


def plot_curves(curves):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    style(ax)
    single = len(curves) == 1
    dodge = [0.0, 0.0, 0.0] if single else [-0.6, 0.0, 0.6]  # sideways shift so error bars do not overlap
    ends = []
    for name, shift, pts, c in curves:
        items = [(s - shift, v) for s, v in pts.items() if s > shift]
        if not items:
            continue
        xs = [s / 1000 + dodge[c] for s, _ in items]
        ys = [v[0] for _, v in items]
        err = [[v[0] - v[1] for _, v in items], [v[2] - v[0] for _, v in items]]
        ax.errorbar(xs, ys, yerr=err, color=COLORS[c], lw=1.2, marker="o", ms=5.5, mec="white", mew=1.0,
                    elinewidth=0.9, capsize=2.5, label=name, zorder=3)
        ends.append([ys[-1], 52.0 if xs[-1] > 45 else xs[-1] + 1.6, f"{name} {ys[-1]:.0f}%"])
    for (label, value), above in zip(OFFICIAL, (True, False)):
        ax.hlines(value, 5, 51.4, color=REF, lw=0.8, linestyles=(0, (4, 3)), zorder=1)
        ax.text(5.6, value + (1.2 if above else -1.2), f"{label}: {value}%", fontsize=7.5, color=TEXT2,
                ha="left", va="bottom" if above else "top")
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 5 points apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 5)
    for y, x, text in ends:
        ax.text(x, y, text, fontsize=8, color=TEXT, va="center", ha="left")
    ax.set_xlim(5, 64)
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}k"))
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Policy training steps", fontsize=8, color=TEXT2)
    if not single:
        ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=TEXT, handlelength=1.8)
    titles(fig, "PushT success rate during training",
           "50 eval episodes per point | bars: 95% Wilson interval | VQ-BeT: steps after its 20k VQ-VAE phase")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.12)
    fig.savefig(os.path.join(OUT, "success_curve.png"), facecolor="white")
    plt.close(fig)
    print("Saved results/success_curve.png")


def plot_tradeoff():
    lat = read_json(os.path.join(OUT, "latency.json"))
    lat_ms = {r["setting"]: r["latency_ms"] for r in lat["rows"]} if lat else {}
    pts = []
    for setting, folder in TRADEOFF:
        o = read_eval(folder)
        if o is None or (lat_ms and setting not in lat_ms):
            continue
        x = lat_ms[setting] if lat_ms else o["eval_ep_s"]
        lo, hi = o["pc_success_ci95"]
        pts.append((setting, x, o["pc_success"], lo, hi))
    if len(pts) < 2:
        print("skip ddim_tradeoff.png: needs at least 2 of the DDPM 100 / DDIM 20 / DDIM 10 evals")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    style(ax)
    xs, ys = [p[1] for p in pts], [p[2] for p in pts]
    err = [[p[2] - p[3] for p in pts], [p[4] - p[2] for p in pts]]
    ax.errorbar(xs, ys, yerr=err, color=COLORS[0], lw=1.2, marker="o", ms=6, mec="white", mew=1.0,
                elinewidth=0.9, capsize=2.5, zorder=3)
    base = next((p[1] for p in pts if p[0] == "DDPM 100"), None)
    for name, x, y, lo, hi in pts:
        faster = f", {base / x:.1f}x faster" if base and x < base else ""
        left, right = x == min(xs), x == max(xs)  # outer labels sit beside the point, middle ones below it
        ax.annotate(f"{name} steps\n{y:.1f}%{faster}", (x, y), xytext=(-10 if left else 10, 0 if left or right else -6),
                    textcoords="offset points", fontsize=8, color=TEXT, va="center" if left or right else "top",
                    ha="right" if left else "left")
    ax.set_xscale("log")
    x_lo, x_hi = min(xs) / 2.4, max(xs) * 2.4
    ax.set_xlim(x_lo, x_hi)
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if x_lo <= t <= x_hi]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    lows, highs = [p[3] for p in pts], [p[4] for p in pts]
    ax.set_ylim(max(0, min(lows) - 10), min(100, max(highs) + 10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    if lat_ms:
        ax.set_xlabel(f"Time for one inference, ms (log scale, batch 1, {lat['device']})", fontsize=8, color=TEXT2)
    else:
        ax.set_xlabel("Eval time per episode, s (log scale)", fontsize=8, color=TEXT2)
    titles(fig, "Fewer denoising steps: speed vs success",
           "Diffusion 50k checkpoint | 500 eval episodes per point | bars: 95% Wilson interval")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.85, bottom=0.13)
    fig.savefig(os.path.join(OUT, "ddim_tradeoff.png"), facecolor="white")
    plt.close(fig)
    print("Saved results/ddim_tradeoff.png")


def plot_threshold():
    rows = [(name, read_episodes(folder), color) for name, folder, color in THRESH]
    rows = [(name, ep, color) for name, ep, color in rows if ep]
    if not rows:
        print("skip threshold_curve.png: no per-episode eval results")
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    style(ax)
    xs = [0.70 + i * 0.0025 for i in range(101)]
    ends = []
    for name, (mr, _), color in rows:
        ys = [coverage_rate(mr, x) for x in xs]
        ax.plot([x * 100 for x in xs], ys, color=color, lw=1.6, zorder=3)
        ends.append([ys[-1], f"{name} {ys[-1]:.1f}%", color])
    ax.axvline(95, color=REF, lw=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.text(94.7, 4, "official success line", rotation=90, fontsize=7.5, color=TEXT2, ha="right", va="bottom")
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 4 points apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 4.5)
    for y, text, color in ends:
        ax.text(95.4, y, text, fontsize=7.5, color=color, va="center", ha="left")
    ax.set_xlim(70, 104.5)
    ax.set_xticks([70, 75, 80, 85, 90, 95])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Coverage threshold (best coverage reached in the episode)", fontsize=8, color=TEXT2)
    titles(fig, "How many episodes reach each coverage level",
           "500 eval episodes, same seeds | diffusion runs are equal up to ~90% and split only near the 95% line")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.12)
    fig.savefig(os.path.join(OUT, "threshold_curve.png"), facecolor="white")
    plt.close(fig)
    print("Saved results/threshold_curve.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    curves = load_curves()
    write_markdown(curves)
    if curves:
        plot_curves(curves)
    plot_tradeoff()
    plot_threshold()


if __name__ == "__main__":
    main()