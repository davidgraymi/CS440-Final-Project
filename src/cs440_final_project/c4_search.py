"""Depth-limited search on Connect Four with a pluggable leaf evaluator (EXPERIMENT-THINKING-LONGER.md, part 3).

Full-width negamax, run level by level on batches of boards as tensors, so leaf evaluations by a
network go through the GPU in large batches. No alpha-beta pruning: it would not batch, and full
width gives the exact same move as alpha-beta with the same evaluator and tie-break.

Boards are the 42-token encoding from connect4.Board.tokens(): row-major, top row first, from the
side to move's perspective (EMPTY / OWN / OPP). Values are from the side to move's perspective:
a proven win scores WIN - 0.01 * plies (so faster wins score higher and always beat any
evaluator score, which lies in [-1, 1]), a draw scores 0, and a live leaf at the depth limit
gets the evaluator's score.

    python -m cs440_final_project.c4_search --eval k1 --depths 0 1 2 3 4 \\
        --out results/c4p/thinking-longer/search-k1.json

Evaluators (--eval):
  zero          every unresolved leaf scores 0: proof search only (used by the tests)
  heuristic     open-window count: windows of 4 with no enemy piece, weighted 1/4/16 by own pieces
  NAME[@K][:value]  a c4p checkpoint after K outer steps (default: its trained steps), scoring a leaf by
                its per-column outcome head (default) or, with :value, its win/draw/loss value head;
                e.g. k1 (fixed 1-step control), D0@4 (long-D after 4 steps). NAME as in c4_tournament,
                plus D0-44k for the 44k-update extension.
Depth 0 means no search: the move is the network's own policy after K steps (the model itself)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .connect4 import EMPTY, H, OPP, OWN, W

WIN = 2.0
CENTER_BONUS = torch.tensor([0, 1, 2, 3, 2, 1, 0], dtype=torch.float64) * 1e-6  # deterministic tie-break

_K = torch.zeros(4, 1, 4, 4)
_K[0, 0, 0, :] = 1            # horizontal
_K[1, 0, :, 0] = 1            # vertical
_K[2, 0] = torch.eye(4)       # diagonal
_K[3, 0] = torch.eye(4).flip(1)  # anti-diagonal


def _window_counts(mask: torch.Tensor) -> torch.Tensor:
    """mask (M, 6, 7) float -> (M, 4, 6, 7) counts of each length-4 window anchored at top-left.
    Windows that run off the board are padded with -100, so they never count as four or as open."""
    x = F.pad(mask[:, None], (0, 3, 0, 3), value=-100.0)
    return F.conv2d(x, _K)


def has_four(mask: torch.Tensor) -> torch.Tensor:
    """mask (M, 6, 7) bool/float -> (M,) bool: any four in a row."""
    return (_window_counts(mask.float()) > 3.5).flatten(1).any(1)


def expand(tok: torch.Tensor):
    """tok (M, 42) uint8, side to move's view -> children (M*7, 42) in the CHILD's side-to-move view,
    plus per child: legal, won (the move just made connects four), drawn (board full, no win)."""
    M = len(tok)
    g = tok.view(M, H, W)
    heights = (g != EMPTY).sum(1)  # (M, 7)
    legal = heights < H
    kids = g.unsqueeze(1).repeat(1, W, 1, 1)  # (M, 7, 6, 7)
    mi, ci = torch.meshgrid(torch.arange(M), torch.arange(W), indexing="ij")
    row = (H - 1 - heights).clamp(min=0)
    s = legal
    kids[mi[s], ci[s], row[s], ci[s]] = OWN
    kids = kids.view(M * W, H, W)
    legal = legal.reshape(-1)
    won = has_four(kids == OWN) & legal
    drawn = (kids != EMPTY).flatten(1).all(1) & legal & ~won
    flipped = kids.clone()
    flipped[kids == OWN] = OPP
    flipped[kids == OPP] = OWN
    return flipped.view(M * W, H * W), legal, won, drawn


def search_moves(tok: torch.Tensor, depth: int, evaluator) -> torch.Tensor:
    """tok (P, 42) uint8 live (non-terminal) positions -> (P,) chosen column after a depth-ply negamax."""
    assert depth >= 1
    P = len(tok)
    frontier = tok
    live_prev = torch.ones(P, dtype=torch.bool)
    levels = []  # per level d = 1..depth: valid, value (from that node's side to move)
    for d in range(1, depth + 1):
        kids, legal, won, drawn = expand(frontier)
        valid = legal & live_prev.repeat_interleave(W)
        val = torch.full((len(kids),), float("nan"), dtype=torch.float64)
        val[valid & won] = -(WIN - 0.01 * d)  # the player to move here has just lost
        val[valid & drawn] = 0.0
        live = valid & ~won & ~drawn
        if d == depth:
            idx = live.nonzero().squeeze(1)
            if len(idx):
                val[idx] = evaluator(kids[idx]).double()
        levels.append((valid, live, val))
        frontier, live_prev = kids, live
    # back up: a live node takes max over its valid children of -child
    for d in range(depth - 1, 0, -1):
        valid_c, _, val_c = levels[d]
        valid_p, live_p, val_p = levels[d - 1]
        sc = (-val_c).masked_fill(~valid_c, -math.inf).view(-1, W).max(1).values
        val_p[live_p] = sc[live_p]
    valid1, _, val1 = levels[0]
    root = (-val1).masked_fill(~valid1, -math.inf).view(P, W) + CENTER_BONUS
    return root.argmax(1)


# --------------------------------------------------------------------------- evaluators


def zero_eval(tok):
    return torch.zeros(len(tok), dtype=torch.float64)


_WEIGHTS = torch.tensor([0.0, 1.0, 4.0, 16.0, 0.0])


def heuristic_eval(tok):
    """Open windows: +w[own pieces] for windows with no enemy piece, -w[enemy] for windows with no
    own piece; squashed with tanh(score / 32). Position is never a won one (those are resolved)."""
    g = tok.view(-1, H, W)
    own, opp = _window_counts((g == OWN).float()), _window_counts((g == OPP).float())
    ok = (own >= 0) & (opp >= 0)  # window lies on the board
    o, e = own.clamp(0, 4).long(), opp.clamp(0, 4).long()
    score = (_WEIGHTS[o] * (ok & (e == 0))).flatten(1).sum(1) - (_WEIGHTS[e] * (ok & (o == 0))).flatten(1).sum(1)
    return torch.tanh(score / 32).double()


# utility of each column outcome class (c4_ponder.col_classes: 0..3 loss, fastest first; 4 draw; 5..8 win)
COL_UTILITY = torch.tensor([-1.0, -0.9, -0.8, -0.7, 0.0, 0.7, 0.8, 0.9, 1.0])


class NetEval:
    """Leaf score from a c4p checkpoint after `steps` outer steps, for the side to move.
    leaf="cols" (default): max over legal columns of the expected utility of the per-column outcome
    head, which knows how fast a win or loss is. leaf="value": P(win) - P(loss) from the value head,
    which does not (so it cannot tell the fastest win, which the tactical set grades, from slower ones)."""

    def __init__(self, ckpt: str, steps: int | None, device, batch_size: int = 512, leaf: str = "cols"):
        from .c4_ponder import one_step
        from .models import ModelConfig, build_model
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.model = build_model("trm", ModelConfig(**ck["cfg"])).to(device).eval()
        self.model.load_state_dict(ck["ema"])
        self.steps = steps or ck.get("args", {}).get("fixed_steps", 0) or ck["cfg"]["n_sup"]
        self.device, self.bs, self.one_step, self.leaf = device, batch_size, one_step, leaf
        self.util = COL_UTILITY.to(device)
        self.n_evals = 0

    @torch.no_grad()
    def _run(self, tok):
        """Fixed batch shape (padded with copies of the first row), so MPS compiles one graph."""
        n = len(tok)
        if n < self.bs:
            tok = torch.cat([tok, tok[:1].expand(self.bs - n, -1)])
        x = tok.long().to(self.device)
        # fp16 on MPS: ~15% faster than fp32 (batch 512 is faster than 1024 or 2048 on the M1)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "mps"):
            e = self.model.embed_inputs(x)
            y, z = self.model.init_carry(len(x), x.device)
            for _ in range(self.steps):
                y, z = self.one_step(self.model, e, y, z)
            o = self.model.answer_logits(y, x)
        return o, y.float(), x, n

    @torch.no_grad()
    def __call__(self, tok):
        out = []
        for i in range(0, len(tok), self.bs):
            o, y, x, n = self._run(tok[i:i + self.bs])
            if self.leaf == "value":
                pv = o.value.float().softmax(-1)
                v = pv[:, 2] - pv[:, 0]
            else:
                eu = self.model.column_logits(y).softmax(-1) @ self.util  # (B, 7)
                legal = x.view(-1, H, W)[:, 0] == EMPTY
                v = eu.masked_fill(~legal, -2.0).max(1).values
            out.append(v[:n].cpu())
        self.n_evals += len(tok)
        return torch.cat(out)

    @torch.no_grad()
    def policy_moves(self, tok):
        out = []
        for i in range(0, len(tok), self.bs):
            o, _, _, n = self._run(tok[i:i + self.bs])
            out.append(o.policy.argmax(-1)[:n].cpu())
        return torch.cat(out)


def make_evaluator(spec: str, device):
    if spec == "zero":
        return zero_eval
    if spec == "heuristic":
        return heuristic_eval
    from .c4_tournament import DEFAULT_PLAYERS, ckpt_path
    players = dict(DEFAULT_PLAYERS, **{"D0-44k": "runs/c4p-long-D-44k/ckpt.pt"})
    spec, _, leaf = spec.partition(":")
    name, _, k = spec.partition("@")
    return NetEval(ckpt_path(players[name]), int(k) if k else None, device, leaf=leaf or "cols")


# --------------------------------------------------------------------------- CLI


def r_buckets():
    return [(0, 4), (5, 10), (11, 20), (21, 42)]


def main(argv=None):
    from .train import pick_device
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eval", required=True)
    p.add_argument("--depths", type=int, nargs="+", required=True)
    p.add_argument("--split", default="tactical")
    p.add_argument("--subset", type=int, default=0, help="first N positions of a fixed random order (0: all)")
    p.add_argument("--max-nodes", type=int, default=600_000, help="leaf nodes per chunk (memory)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    torch.set_num_threads(2)
    device = pick_device(args.device)
    d = np.load(f"data/c4v2_{args.split}.npz")
    order = np.random.default_rng(0).permutation(len(d["tokens"]))
    if args.subset:
        order = np.sort(order[:args.subset])
    tok = torch.from_numpy(d["tokens"][order].astype(np.uint8))
    optimal, r = d["optimal"][order].astype(bool), d["req_depth"][order]
    winning = d["scores"][order] > 0  # keeps the win (any winning column; INVALID is negative)
    ev = make_evaluator(args.eval, device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res.update(eval=args.eval, split=args.split, n=len(tok), subset=args.subset)
    res.setdefault("depths", {})
    for depth in args.depths:
        t0 = time.time()
        if depth == 0:
            assert isinstance(ev, NetEval), "depth 0 = the network's own policy"
            moves = ev.policy_moves(tok)
        else:
            chunk = max(1, args.max_nodes // W ** depth)
            moves = torch.cat([search_moves(tok[i:i + chunk], depth, ev) for i in range(0, len(tok), chunk)])
        ok = optimal[np.arange(len(tok)), moves.numpy()]
        keeps = winning[np.arange(len(tok)), moves.numpy()]
        res["depths"][str(depth)] = dict(
            acc=round(float(ok.mean()), 4), keeps_win=round(float(keeps.mean()), 4),
            by_r={f"{lo}-{hi}": round(float(ok[(r >= lo) & (r <= hi)].mean()), 4) for lo, hi in r_buckets()},
            sec=round(time.time() - t0, 1))
        np.save(out_path.with_name(f"{out_path.stem}-d{depth}-moves.npy"), moves.numpy().astype(np.int8))
        out_path.write_text(json.dumps(res, indent=1))
        print(f"{args.eval} depth {depth}: acc {ok.mean():.4f} keeps win {keeps.mean():.4f}  {res['depths'][str(depth)]['by_r']}  "
              f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
