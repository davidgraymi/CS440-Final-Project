"""Tests for the batched negamax in c4_search.py."""
import numpy as np
import pytest
import torch

from cs440_final_project import c4_search as S
from cs440_final_project.connect4 import INVALID, Board, depth_from_score, random_position, search_baseline_accuracy


def _positions(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        b = random_position(rng, int(rng.integers(0, 36)))
        if b is not None:
            out.append(b)
    return out


def test_expand_matches_board():
    boards = _positions(60)
    kids, legal, won, drawn = S.expand(torch.from_numpy(np.stack([b.tokens() for b in boards])))
    for i, b in enumerate(boards):
        for c in range(7):
            j = 7 * i + c
            assert legal[j] == (c in b.legal())
            if not legal[j]:
                continue
            assert bool(won[j]) == b.is_winning_move(c)
            child = Board()
            for m in b.moves + [c]:
                child.play(m)
            assert (kids[j].numpy() == child.tokens()).all()
            assert bool(drawn[j]) == (child.n == 42 and not b.is_winning_move(c))


def test_has_four_on_every_line_shape():
    for cells in ([(0, 0), (0, 1), (0, 2), (0, 3)], [(2, 6), (3, 6), (4, 6), (5, 6)],
                  [(0, 0), (1, 1), (2, 2), (3, 3)], [(2, 6), (3, 5), (4, 4), (5, 3)]):
        m = torch.zeros(1, 6, 7)
        for r, c in cells:
            m[0, r, c] = 1
        assert S.has_four(m)[0]
        m[0, cells[1][0], cells[1][1]] = 0
        assert not S.has_four(m)[0]


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_proof_search_agrees_with_exact_baseline(depth):
    """With no evaluator, depth-k negamax is the search that search_baseline_accuracy scores exactly:
    it finds the optimal move whenever the baseline is certain to, and otherwise never picks a move
    that provably loses within k plies while some other move does not."""
    d = np.load("data/c4v2_tactical.npz")
    idx = np.random.default_rng(1).choice(len(d["tokens"]), 150, replace=False)
    tok = torch.from_numpy(d["tokens"][idx].astype(np.uint8))
    moves = S.search_moves(tok, depth, S.zero_eval).numpy()
    for i, m in zip(idx, moves):
        sc, n = d["scores"][i], int(d["n_moves"][i])
        assert sc[m] != INVALID
        if search_baseline_accuracy(sc, n, depth) == 1.0:
            assert d["optimal"][i][m]
        refuted = [c for c in range(7) if sc[c] != INVALID and sc[c] < 0 and depth_from_score(int(sc[c]), n) <= depth]
        if len(refuted) < sum(sc != INVALID):
            assert m not in refuted


def test_heuristic_is_antisymmetric():
    boards = _positions(40, seed=3)
    tok = torch.from_numpy(np.stack([b.tokens() for b in boards]))
    swapped = tok.clone()
    swapped[tok == S.OWN], swapped[tok == S.OPP] = S.OPP, S.OWN
    assert torch.allclose(S.heuristic_eval(tok), -S.heuristic_eval(swapped))
