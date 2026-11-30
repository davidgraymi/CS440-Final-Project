# Experiment plan v4: why does the thinking stop at about 10 steps?

Status: proposed 2026-11-27. Parts 0 and 3 (no training) done 2026-11-27; results in section 8. Parts 1 and 2 (training) not started. This plan follows [EXPERIMENT-OUTER-LOOP.md](EXPERIMENT-OUTER-LOOP.md) and keeps its dataset, labels, evaluation sets, model family and safety setup.

## 1. Where the outer-loop experiment left us

The outer-loop design (D: shallow steps, full credit across steps, per-column target, PonderNet halting) is the best model we have, but it does not think longer on harder positions.

| | Tactical accuracy | Note |
|---|---|---|
| Fixed 1 step (k1) | 81.8% | one pass, no recursion |
| Fixed 8 / 24 steps | 84.2% / 86.0% | graded at the last step |
| D, 22k updates | 88.1% | adaptive; seed 1: 87.3% |
| D, 44k updates | 91.0% | +2.9 points (95% CI +2.5 to +3.3) over 22k, same positions |

Three observations limit the claim that D learned to "search internally":

1. **Accuracy stops rising at 8–12 steps.** D at 44k: 90.8% at step 8, 91.1% at 12, 90.9% at 24. The fixed-24 control also flattens.
2. **Effort does not track difficulty.** D's average stop step is 9.0, 9.8, 9.8 and 8.9 for r = 0–4, 5–10, 11–20 and 21+. The 44k extension did not change this (8.6 to 10.0).
3. **The gain comes from training, not from the stop decision.** D forced to stop at a fixed 9 steps scores within 0.3 points of its adaptive result.

Compared with search, D's profile is that of an evaluation function, not of a search. The existing exact baseline (`search_baseline_accuracy`, depth-limited search with no evaluation function, EXPERIMENT.md 5.2) is perfect up to its horizon and at chance beyond it. D is graded:

| r | Search k=4 | k=10 | k=13 | k=20 | D 22k | D 44k |
|---|---|---|---|---|---|---|
| 0–4 | 100% | 100% | 100% | 100% | 99.5% | 99.8% |
| 5–10 | 24% | 100% | 100% | 100% | 86.1% | 89.6% |
| 11–20 | 21% | 24% | 77% | 100% | 78.7% | 83.8% |
| 21+ | 16% | 17% | 17% | 21% | 71.3% | 76.7% |
| All | 49% | 76% | 90% | 96% | 88.1% | 91.0% |

**Question for this plan:** is the plateau a limit of the idea, or of three choices in our setup?

| Suspected cause | Current setting | Why it would cap thinking |
|---|---|---|
| Halting penalty | β = 0.1 × KL to a geometric prior with mean 6 | Rewards stopping early |
| Halting-weighted loss | step k's task loss weighted by p_k | Steps the model rarely stops at (15–24) get almost no gradient, so they never learn to add anything |
| State size | y, z: 43 slots × 256 each | May be too small to carry a deeper calculation |

Part 3 gives the yardstick for all of these: **how many plies of explicit search a model's internal thinking is worth**.

## 2. Part 0: diagnostics on existing checkpoints (no training)

`scripts/c4p/thinking_diagnostics.py`. Every c4p model (D0, D0-44k, D1, C, A, k24, k8, k4, k1) unrolled for 48 steps (twice the trained 24) on the full tactical set. Per position and step: move correct, stop logit, and the relative change of each state, ‖y_k − y_{k−1}‖ / ‖y_{k−1}‖ (same for z).

- **Fixed point?** If the state stops changing by about step 10 for D and k24 alike, the model has stopped computing, and a bigger state alone is unlikely to help; the training objective is the place to look.
- **Extrapolation?** Accuracy at steps 25–48. Search improves with more depth; does D improve, stay flat, or degrade past its training horizon?

Output: `results/c4p/thinking-longer/diagnostics.json` and `diag-<model>.npz`.

## 3. Part 1: remove the pressure to stop early (training)

Arms, all with D's settings and 22k updates (compare with **D at 22k**, not 44k):

| Arm | Change from D | Tests |
|---|---|---|
| **P0** | β = 0 (no KL term) | Does the model think longer with no penalty? |
| **P16** | prior mean 16 instead of 6 | Regularised, but centred on long thinking |
| **DS** | Equal weight on every step's task loss. Stop head trained separately with binary cross-entropy to predict "my current move is optimal" (TRM-style). About 30 lines of code | Trains all 24 steps fully, and separates learning from stopping |

Risk for P0: early in training all steps are equally bad, and the halting distribution can collapse onto step 1, after which later steps get no gradient. Check at 2k updates: if the mean stop step is below 2, stop the run and restart P0 from D's 22k checkpoint (noting that it then inherits D's habits).

## 4. Part 2: a bigger latent state (training)

| Arm | Change | Parameters | Cost per step | Tests |
|---|---|---|---|---|
| **S16** | 15 extra state slots not tied to a board cell (`n_prefix` 1 → 16) | about the same | about +35% | More memory, same network: is state size the bottleneck? |
| **W512** | width 256 → 512 | 1.25M → about 5M | about 3–4× | More memory and a bigger network; more likely to help, but confounded. Runs on the MacBook |

## 5. Part 3: the search comparison (no training)

`src/cs440_final_project/c4_search.py`: full-width negamax to depth d, run level by level on batches of boards, so leaf evaluations by a network go through the GPU in batches. Proven wins score 2 − 0.01 × plies (faster wins first, always above any evaluator score), draws 0, unresolved leaves get the evaluator's score in [−1, 1]. Tie-break toward the centre. No alpha-beta pruning: it does not batch, and full width picks the same move with the same evaluator.

Leaf evaluators:

| Evaluator | What it is | Role |
|---|---|---|
| `zero` | every unresolved leaf scores 0 | Proof search; the unit tests check it against the exact baseline |
| `heuristic` | open windows of 4 (no enemy piece), weighted 1 / 4 / 16 by own pieces, minus the same for the opponent, tanh(score / 32) | A classic hand-written engine, no learning |
| `k1` | the fixed 1-step model: max over legal columns of the expected utility of its per-column outcome head | **The key comparison**: learned evaluation with no recursion, plus explicit search |
| `k1:value` | same model, win/draw/loss value head | Shows why the outcome head is used (below) |
| `D0@4`, `D0@10` | D after 4 or 10 internal steps, outcome head | Is compute better spent on internal steps or explicit plies? |

**Measurement note.** The tactical set grades the *fastest* win, and 54% of its positions also have slower winning moves. A win/draw/loss value cannot tell them apart, so search on the value head is penalised for choosing a slower win: on a 500-position check, k1 + 1 ply scored 73.6% with the value head and 77.4% with the outcome head, against 80.0% for the network's own move. Every result therefore reports two scores: **optimal** (fastest win, as before) and **keeps the win** (any winning move).

**Headline number: search-equivalent depth.** The number of plies of k1-leaf search needed to match a model's accuracy. For example, "D at 10 steps ≈ k1 + 3 plies" would mean D's internal thinking is worth 3 plies of explicit search on top of a one-pass network. Parts 1 and 2 report it for every arm.

Runs (`scripts/c4p/thinking_part0_part3.sh`; full tactical set of 12,991 unless noted):

| Evaluator | Depths |
|---|---|
| heuristic | 1–4; 5 on a 2,000-position subset |
| k1 | 0–3; 4 on 2,000; 5 on 500 |
| k1:value | 1–3 |
| D0@4 | 0–2; 3 on 2,000 |
| D0@10 | 0–1; 2 on 2,000 |

Subsets are the first N of a fixed random order (seed 0), so results on the same N are paired. Cost: the network runs at about 2,900 leaf evaluations per second on the M1 GPU (batch 512, fp16; batch 1,024 and 2,048 are slower, so a larger memory cap would not help). A depth-d search needs up to 7^d leaves per position, so k1 at depth 4 on the full set would take about 2.5 h; hence the subsets.

Output: `results/c4p/thinking-longer/search-*.json` (accuracy and keeps-win, overall and by r) and `search-*-d<depth>-moves.npy` (chosen column per position). Position order in the `.npy` files: for full-set runs, `np.random.default_rng(0).permutation(N)` (entry j is position `order[j]`); for `--subset n` runs, `np.sort(order[:n])`.

## 6. Decision criteria (set before the results)

Seed noise is about 1 point (D seed 0: 88.1%, seed 1: 87.3%). An arm counts as **thinking longer** only if all three hold on the tactical set:

1. Accuracy keeps rising after step 12: acc@24 − acc@12 > 1 point (D: −0.1).
2. Effort tracks difficulty: Spearman correlation of stop step with r above 0.3 (D: about 0).
3. At least 3 points above D at 22k on r ≥ 11.

Each arm also gets its **search-equivalent depth** from part 3.

Interpretation:

- An arm passes: the plateau came from how we trained; the idea survives.
- Nothing passes but the search-equivalent depth rises: internal computation gets stronger, not longer.
- Nothing moves: a strong negative result. At this scale, a recursive model learns a fixed-depth evaluation, not a search procedure that scales with thinking time.

## 7. Budget and order

| Order | Work | Where | Time |
|---|---|---|---|
| 1 | Parts 0 and 3 | mini, guarded | about 3–4 h (started 2026-11-27 10:44) |
| 2 | P0 and DS | MacBook and mini in parallel | about 18 h |
| 3 | P16 and S16 | both | about 18 h |
| 4 | W512 | MacBook | about 1–1.5 days |
| 5 | Combine the best of parts 1 and 2, second seed if it passes | both | about 1 day |

All jobs run under `scripts/guarded_run.sh` (memory guard, AdGuard DNS guard on the mini, MPS cap 0.3, nice 19).

## 8. Results: parts 0 and 3 (2026-11-27)

Run log: `runs/queue/thinking-part0-part3.log` on the mini, 10:44–13:14, no guard stops.

### 8.1 Part 0: the adaptive models settle; the fixed-step models diverge

Tactical set, all 12,991 positions, 48 steps (`results/c4p/thinking-longer/diagnostics.json`). State change is the median relative change of y per step.

| Model | Accuracy at trained steps | At step 48 | State change at its trained steps | At step 48 |
|---|---|---|---|---|
| D 22k | 88.3% (24) | 87.7% | 0.69% | 0.10% |
| D 44k | 90.9% (24) | 90.8% | 0.49% | 0.05% |
| D seed 1 | 87.2% (24) | 86.7% | 0.60% | 0.09% |
| C | 86.6% (24) | 86.3% | 0.45% | 0.06% |
| A | 77.3% (24) | 75.9% | 1.01% | 0.33% |
| Fixed 24 | 86.0% (24) | 49.8% | 12.8% | 9.0% |
| Fixed 8 | 84.2% (8) | 33.5% | 30.4% | 11.9% |
| Fixed 4 | 85.5% (4) | 33.8% | 57.9% | 19.5% |
| Fixed 1 | 81.8% (1) | 21.9% | 143% | 20.3% |

- The halting-trained models converge to a fixed point: by step 24 the state barely changes, and steps 25–48 neither help nor hurt.
- The fixed-step models never settle and fall apart past their trained step count (fixed 1 at 48 steps is near chance).
- Neither kind improves with more steps. For the adaptive models, the training has the state stop changing, which points at the halting objective (part 1) rather than state size (part 2) as the first thing to change.

### 8.2 Part 3: D's thinking is worth about 4–5 plies of search

Fastest-win accuracy; "keeps" = any winning move. Full-set runs are compared on subsets by position (subsets are the first N of a fixed random order, so the 500 are inside the 2,000).

On the 2,000-position subset:

| Setup | Accuracy | Keeps the win |
|---|---|---|
| Heuristic + 4 / + 5 plies | 67.0% / 74.1% | 86.1% / 87.8% |
| k1 (one pass), no search | 82.5% | 93.2% |
| k1 + 1 / 2 / 3 / 4 plies | 79.8% / 81.3% / 85.5% / 87.0% | 93.5% / 94.4% / 95.8% / 95.7% |
| D after 4 steps, + 0 / 1 / 2 / 3 plies | 83.4% / 82.0% / 83.2% / 86.5% | 94.3% / 94.0% / 95.2% / 96.0% |
| D after 10 steps, + 0 / 1 / 2 plies | 88.0% / 86.1% / 87.3% | 96.4% / 96.8% / 97.2% |
| **D 22k (adaptive)** | **88.1%** | |
| **D 44k (adaptive)** | **91.5%** | |

On the 500-position subset, by r (positions per bucket: 171, 176, 136, 17):

| Setup | All | r 0–4 | r 5–10 | r 11–20 | r 21+ |
|---|---|---|---|---|---|
| k1, no search | 80.0% | 98.8% | 73.3% | 66.2% | 70.6% |
| k1 + 3 plies | 85.4% | 100% | 86.9% | 66.9% | 70.6% |
| k1 + 4 plies | 89.2% | 100% | 91.5% | 74.3% | 76.5% |
| k1 + 5 plies | 89.4% | 100% | 95.5% | 71.3% | 64.7% |
| D 22k | 86.8% | 100% | 84.7% | 75.0% | 70.6% |
| D 44k | 91.4% | 100% | 90.3% | 82.4% | 88.2% |

- **Search-equivalent depth.** D at 22k is worth about 4 plies of k1-leaf search: it beats k1 + 4 plies on the 2,000 subset (88.1% vs 87.0%) and loses to it on the 500 (86.8% vs 89.2%). D at 44k beats k1 + 5 plies (91.4% vs 89.4%). D uses about 10 network steps per move; k1 + 4 plies uses up to 2,401 leaf evaluations, k1 + 5 up to 16,807.
- **Where each wins.** Search wins within its horizon (r 5–10: 95.5% at 5 plies vs 84.7–90.3% for D). D wins on deep positions it cannot reach (r 11–20: 75.0% and 82.4% vs 71–74%).
- **Explicit search on top of D does not raise fastest-win accuracy** (D after 10 steps: 88.0% alone, 86.1% with 1 ply, 87.3% with 2), though it does raise keeps-the-win (96.4% → 97.2%). The outcome head's win-distance bands are coarse, so search avoids losing the win but often picks a slower one.
- **Odd–even effect.** 1 and 2 plies barely change k1's accuracy; 3 plies adds 4 points. The usual effect of minimax over an imperfect evaluator.
- **Learned vs. hand-written evaluation.** The heuristic with 5 plies is 8 points below k1 with no search.
- **Value head vs. outcome head** (k1 + 1 / 2 / 3 plies, full set): 75.2% / 76.7% / 81.4% with the win/draw/loss value head, against 80.4% / 81.9% / 86.3% with the outcome head, as expected from the measurement note in section 5.

### 8.3 Conclusion so far

D's internal thinking replaces about 4–5 plies of explicit search at a small fraction of the cost, and its advantage is on positions too deep for that search. But the amount is fixed by training: the adaptive models converge to a fixed point and the fixed-step models diverge, so neither buys more depth with more steps. Part 1 (training objective) is the next test.
