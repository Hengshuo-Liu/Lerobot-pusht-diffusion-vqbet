# make_gifs.py - turn eval videos into small GIFs for the README.
# Usage (in D:\lerobot_work): python make_gifs.py
# For each model it picks the first success and the first failure among the
# 10 recorded episodes (episode 0-9) and writes results/gifs/<model>_<success|failure>.gif
import json
import os

import cv2
from PIL import Image

MODELS = [("diffusion", "outputs/eval/my_diffusion_50k"),
          ("vqbet", "outputs/eval/vqbet_70k")]
SIZE = 192      # GIF width and height in pixels
EVERY = 2       # keep every 2nd frame (video is 10 fps -> GIF 5 fps, same real speed)
OUT = "results/gifs"


def episodes(folder):
    with open(os.path.join(folder, "eval_info.json"), encoding="utf-8") as f:
        m = json.load(f)["per_task"][0]["metrics"]
    return m["successes"], m["max_rewards"]


def to_gif(mp4, gif):
    cap = cv2.VideoCapture(mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    frames, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % EVERY == 0:
            rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb).quantize(colors=64, method=Image.Quantize.MEDIANCUT))
        i += 1
    cap.release()
    if not frames:
        print(f"  cannot read {mp4}")
        return False
    frames += [frames[-1]] * 5  # hold the last frame a bit
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(1000 * EVERY / fps),
                   loop=0, optimize=True)
    print(f"  saved {gif} ({len(frames)} frames, {os.path.getsize(gif) / 1e6:.1f} MB)")
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, folder in MODELS:
        if not os.path.exists(os.path.join(folder, "eval_info.json")):
            print(f"skip {name}: no {folder}/eval_info.json")
            continue
        succ, maxr = episodes(folder)
        vids = os.path.join(folder, "videos", "PushT-v0_0")
        print(f"{name}:")
        for want, label in ((True, "success"), (False, "failure")):
            ep = next((e for e in range(10) if succ[e] == want
                       and os.path.exists(os.path.join(vids, f"eval_episode_{e}.mp4"))), None)
            if ep is None:
                print(f"  no {label} among the 10 recorded episodes")
                continue
            cov = ">= 95%" if want else f"{maxr[ep] * 0.95 * 100:.1f}%"
            print(f"  {label}: episode {ep}, best coverage {cov}")
            to_gif(os.path.join(vids, f"eval_episode_{ep}.mp4"), os.path.join(OUT, f"{name}_{label}.gif"))


if __name__ == "__main__":
    main()