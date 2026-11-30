"""EXPERIMENT-THINKING-LONGER.md part 0: does the latent state stop changing, and does accuracy
improve past the trained number of steps? No training.

For each model, unroll K steps (default 48, twice the trained 24) on the tactical set and record per
position and step: whether the move is optimal, the stop logit, and the relative change of each
state, |y_k - y_{k-1}| / |y_{k-1}| (same for z; norms over the whole state tensor of one position).

    python scripts/c4p/thinking_diagnostics.py --out results/c4p/thinking-longer/diagnostics.json

Writes the JSON summary plus one .npz per model (move_ok, q, dy, dz as float16)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cs440_final_project.c4_ponder import halting_dist, one_step, stop_step
from cs440_final_project.c4_search import r_buckets
from cs440_final_project.c4_tournament import DEFAULT_PLAYERS, ckpt_path
from cs440_final_project.models import ModelConfig, build_model
from cs440_final_project.train import pick_device

MODELS = dict(DEFAULT_PLAYERS, **{"D0-44k": "runs/c4p-long-D-44k/ckpt.pt"})


@torch.no_grad()
def unroll(model, tok, K, device, bs=512):
    N = len(tok)
    ok = np.zeros((N, K), bool)
    q = np.zeros((N, K), np.float32)
    dy = np.zeros((N, K), np.float32)
    dz = np.zeros((N, K), np.float32)
    for i in range(0, N, bs):
        x = torch.from_numpy(tok[i:i + bs]).long().to(device)
        opt = torch.from_numpy(OPTIMAL[i:i + bs]).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "mps"):
            e = model.embed_inputs(x)
            y, z = model.init_carry(len(x), device)
            for k in range(K):
                y2, z2 = one_step(model, e, y, z)
                dy[i:i + bs, k] = ((y2 - y).float().flatten(1).norm(dim=1) / y.float().flatten(1).norm(dim=1)).cpu().numpy()
                dz[i:i + bs, k] = ((z2 - z).float().flatten(1).norm(dim=1) / z.float().flatten(1).norm(dim=1)).cpu().numpy()
                y, z = y2, z2
                o = model.answer_logits(y, x)
                ok[i:i + bs, k] = opt.gather(1, o.policy.argmax(-1, keepdim=True)).squeeze(1).cpu().numpy()
                q[i:i + bs, k] = model.q_head(y[:, 0]).float().squeeze(-1).cpu().numpy()
    return ok, q, dy, dz


def main():
    global OPTIMAL
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="D0,D0-44k,D1,C,A,k24,k8,k4,k1")
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/c4p/thinking-longer/diagnostics.json")
    args = p.parse_args()
    torch.set_num_threads(2)
    device = pick_device(args.device)
    d = np.load("data/c4v2_tactical.npz")
    tok, r = d["tokens"].astype(np.uint8), d["req_depth"]
    OPTIMAL = d["optimal"].astype(bool)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    for name in args.models.split(","):
        t0 = time.time()
        ck = torch.load(ckpt_path(MODELS[name]), map_location="cpu", weights_only=True)
        model = build_model("trm", ModelConfig(**ck["cfg"])).to(device).eval()
        model.load_state_dict(ck["ema"])
        trained = ck.get("args", {}).get("fixed_steps", 0) or ck["cfg"]["n_sup"]
        ok, q, dy, dz = unroll(model, tok, args.steps, device)
        np.savez_compressed(out.with_name(f"diag-{name}.npz"), move_ok=ok, q=q.astype(np.float16),
                            dy=dy.astype(np.float16), dz=dz.astype(np.float16))
        adaptive = not ck.get("args", {}).get("fixed_steps", 0)
        rec = dict(trained_steps=trained, adaptive=adaptive,
                   acc_by_step=ok.mean(0).round(4).tolist(),
                   acc_by_step_r={f"{lo}-{hi}": ok[(r >= lo) & (r <= hi)].mean(0).round(4).tolist() for lo, hi in r_buckets()},
                   dy_median=np.median(dy, 0).round(5).tolist(), dz_median=np.median(dz, 0).round(5).tolist(),
                   dy_p90=np.percentile(dy, 90, 0).round(5).tolist(), dz_p90=np.percentile(dz, 90, 0).round(5).tolist())
        if adaptive and args.steps >= trained:  # stop step from the first `trained` steps, as at training time
            s = stop_step(halting_dist(torch.from_numpy(q[:, :trained]))).numpy()
            rec["acc_at_stop"] = round(float(ok[np.arange(len(ok)), s - 1].mean()), 4)
            rec["mean_stop"] = round(float(s.mean()), 3)
        res[name] = rec
        out.write_text(json.dumps(res))
        a, t = rec["acc_by_step"], min(trained, args.steps)
        print(f"{name}: acc@1 {a[0]:.3f} @{t} {a[t - 1]:.3f} @{args.steps} {a[-1]:.3f} | "
              f"dy@{t} {rec['dy_median'][t - 1]:.4f} @{args.steps} {rec['dy_median'][-1]:.4f} "
              f"| dz@{t} {rec['dz_median'][t - 1]:.4f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
