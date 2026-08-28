# Breakout RL

**Tabular Q-learning experiments on a from-scratch Breakout clone.**

![Python](https://img.shields.io/badge/python-3.12-blue)
![Pygame](https://img.shields.io/badge/pygame-2.6-informational)
![License](https://img.shields.io/badge/license-MIT-green)
![Algorithm](https://img.shields.io/badge/algorithm-tabular%20Q--learning-orange)

![Gameplay](https://github.com/MuhammadSafeer786/Breakout_Reinforcement_Learning_Experiment/blob/main/assets/gameplay_training.png)

This repo is a physics-accurate Breakout implementation built as a testbed for
a single question: **how far can a plain tabular Q-learning agent go if the
state representation is engineered well, instead of thrown at the problem
raw?** It documents three iterations of that state representation, each one
measured, not assumed — with real training runs backing every number below.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Controls](#controls)
- [The Experiments](#the-experiments)
  - [v1 — Naive full-resolution state](#v1--naive-full-resolution-state)
  - [v2 — Domain-informed redesign](#v2--domain-informed-redesign)
  - [v3 — Symmetry folding and adaptive learning](#v3--symmetry-folding-and-adaptive-learning)
- [Final State Representation](#final-state-representation)
- [Reward Shaping](#reward-shaping)
- [Learning Algorithm](#learning-algorithm)
- [Results](#results)
- [Lessons Learned](#lessons-learned)
- [Reproducing the Results](#reproducing-the-results)
- [Roadmap](#roadmap)
- [License](#license)

---

## Overview

The environment is a hand-rolled Breakout engine (`pygame` for physics and
rendering only — no game-engine dependency), exposing a Gym-style API:

```python
state = env.reset()
next_state, reward, done = env.step(action)   # action in {LEFT, STAY, RIGHT}
```

50 bricks (5x10), sub-stepped ball physics with wall/paddle/brick reflection,
paddle-offset-based bounce angles, angle stabilization to prevent
near-horizontal infinite rallies, and speed-up every 5 bricks destroyed.

On top of that sits a tabular Q-learning agent — no neural network, no
function approximation, just a Python dict mapping discretized states to
action-values. The interesting work is entirely in *how the continuous game
state gets discretized*, since that choice single-handedly determines whether
tabular Q-learning is even feasible.

## Project Structure

```
breakout_rl/
├── config.py              # all tunable constants (physics, binning, reward shaping)
├── main.py                 # manual play (arrow keys) — no agent
├── train_qlearning.py      # fast trainer: mostly headless, renders every N steps
├── train_visual.py         # full-visual trainer: renders + real-time controls every frame
├── env/
│   └── breakout_env.py     # physics, state discretization, reward shaping
└── rl/
    ├── qlearning_agent.py  # epsilon-greedy tabular Q-learning + symmetry folding
    └── model_utils.py      # pickle save/load for the Q-table and training progress
scripts/
└── plot_training.py        # regenerates assets/training_curves.png from a real run
assets/                      # gameplay screenshot + training charts used in this README
```

## Quick Start

```bash
python -m venv venv
venv\Scripts\activate           # Windows
source venv/bin/activate        # macOS / Linux
pip install -r breakout_rl/requirements.txt

cd breakout_rl
python main.py                 # play it yourself
python train_visual.py         # watch the agent train, every frame, with live controls
python train_qlearning.py      # train fast, with the same controls, rendering only occasionally
```

Both trainers auto-load `qlearning.pkl` on startup (if present) and save to it
periodically, so training is resumable across sessions.

## Controls

Both `train_visual.py` and `train_qlearning.py` share the same keyboard controls
(the fast trainer just renders less often — the controls behave identically):

| Key | Action |
|---|---|
| `S` | Save the model immediately |
| `R` | Reset the current episode |
| `T` | Toggle evaluation mode (epsilon → 0, greedy policy only) |
| `E` | Resume exploration (epsilon → 0.2, if it had decayed near the floor) |
| `↑` | Increase epsilon by 0.05 |
| `↓` | Decrease epsilon by 0.05 |
| `Q` | Save and quit |

`main.py` uses the arrow keys to move the paddle directly; `R` restarts after
a loss.

---

## The Experiments

The core of this project isn't the game — it's three successive redesigns of
`get_state()`, each aimed at cutting the state space down without throwing
away information the agent actually needs.

### v1 — Naive full-resolution state

The original implementation discretized everything literally:

```python
(paddle_x_bin, ball_x_bin, ball_y_bin, ball_dx_bin, ball_dy_bin)
```

with 20px position bins and 9 velocity bins per axis. On paper that's:

```
paddle_x(36) × ball_x(40) × ball_y(31) × vel_x(9) × vel_y(9) ≈ 3,615,840 states
```

A table that large is a non-starter for tabular Q-learning on a CPU — most
cells would never be visited even once across a realistic training budget,
and the two 9-bin velocity axes alone contributed an 81x multiplier for
information (speed magnitude) that barely matters for paddle control.

### v2 — Domain-informed redesign

The first rewrite removed redundancy by encoding domain knowledge instead of
raw sensor values:

```python
(relative_ball_x_bin, predicted_landing_x_bin, ball_y_bin,
 dx_direction, dy_direction, bricks_left_bin)
```

Key ideas:
- **Predicted landing position** — instead of making the agent infer "where
  will the ball be" from raw position + velocity, a helper projects the
  ball's trajectory forward (with wall-reflection math) to paddle height and
  bins *that*. This directly gives the agent the one number that matters.
- **Direction instead of magnitude** — `dx_direction`/`dy_direction` ∈ {-1, +1}
  replaced the two 9-bin velocity axes, since paddle control cares about
  *which way* the ball is heading far more than *how fast*.
- **Brick-count awareness** — `bricks_left_bin` (5 coarse buckets) so the
  agent's value estimates can reflect progress toward clearing the level.

This dropped the theoretical space to:

```
rel_x(75) × landing_x(40) × ball_y(31) × dir_x(2) × dir_y(2) × bricks(5) ≈ 1,860,000 states
```

Roughly half the raw count, but the real win was structural: the two
81-way velocity combinations collapsed to 4.

### v3 — Symmetry folding and adaptive learning

The second rewrite went further, on the observation that `relative_ball_x_bin`
and `predicted_landing_x_bin` were two encodings of almost the same fact —
"where does the paddle need to be" — and that `ball_y_bin` × `dy_direction`
only really matters as a coarse urgency signal, not a precise coordinate:

```python
(landing_offset_bin, urgency_bin, dx_direction, bricks_left_bin)
```

- `landing_offset_bin` = binned `predicted_landing_x − paddle.centerx` — the
  single number that actually drives the correct action, replacing two
  redundant position axes with one.
- `urgency_bin` ∈ {receding, approaching-far, approaching-mid,
  approaching-close} — collapses ~62 combinations of `ball_y_bin` ×
  `dy_direction` into 4.
- **Left-right symmetry folding** in the agent (not the environment): the
  board is mirror-symmetric, so any state with a negative offset is
  canonicalized to its positive mirror (negating `dx_direction` too), the
  action is chosen for the canonical state, and `LEFT`/`RIGHT` is flipped
  back before it's returned. This merges every mirror-image pair of states
  into one table entry — free data efficiency, no information lost.

Raw state count: `landing_offset(49) × urgency(4) × dir_x(2) × bricks(5) = 1,960`.
After symmetry folding, the Q-table only ever needs **1,000 canonical
entries**.

Alongside the state redesign, three algorithmic changes shipped in the same
pass:

1. **Optimistic initialization** — new Q-entries start at `+5.0` instead of
   `0`, so unexplored actions look attractive without relying purely on
   epsilon-randomness to find them.
2. **Visit-count learning rate** — `alpha = max(alpha_min, 1 / visits[s, a])`
   replaces a fixed `alpha = 0.1`, so frequently-seen states converge fast
   while rare ones stay adaptive.
3. **Potential-based reward shaping** — replaced an ad hoc flat `±0.05` nudge
   with `SHAPING_WEIGHT × (γ·Φ(s′) − Φ(s))` where `Φ(s) = -|paddle.centerx −
   predicted_landing_x| / WIDTH`. This form is provably policy-invariant
   (Ng et al., 1999) — it densifies the reward signal without biasing the
   optimal policy the way an arbitrary shaping term could.

---

## Final State Representation

| Field | Meaning | Values |
|---|---|---|
| `landing_offset_bin` | binned `predicted_landing_x − paddle.centerx` | 25 canonical (±24 raw, folded) |
| `urgency_bin` | 0 = receding · 1 = far · 2 = mid · 3 = close | 4 |
| `dx_direction` | ball's current horizontal direction | 2 (±1, folded with offset) |
| `bricks_left_bin` | 0–10 · 11–20 · 21–30 · 31–40 · 41+ | 5 |

**Landing prediction** (`predict_landing_x`) projects the ball's trajectory
to paddle height using its current velocity, reflecting off the side walls
(and, if the ball is moving upward, off the top wall first) via:

```python
def reflect(x, lo, hi):
    span = hi - lo
    period = 2 * span
    x = (x - lo) % period
    return lo + (period - x if x > span else x)
```

which correctly folds any number of wall bounces into the valid range in
closed form.

## Reward Shaping

| Event | Reward |
|---|---|
| Brick destroyed | `+20` |
| Level cleared | `+100` |
| Paddle hit | `+1` |
| Landing-zone shaping | `SHAPING_WEIGHT × (γ·Φ(s′) − Φ(s))`, `Φ = -\|offset\| / WIDTH` |
| Per frame | `-0.01` |
| Ball missed (loss) | `-100` |

## Learning Algorithm

Standard epsilon-greedy tabular Q-learning, with:

- `epsilon` decaying **per step** (not per episode) — with the smaller state
  space, a full episode now visits enough states that per-episode decay was
  too slow to reach a useful exploitation rate within a practical episode
  budget.
- `alpha = max(alpha_min, 1 / visits[state, action])`, `alpha_min = 0.05`
- Optimistic Q-init at `+5.0`
- `gamma = 0.99`

---

## Results

![Training curves](assets/training_curves.png)

From a real, reproducible **6,000-episode headless run** (see
[Reproducing the Results](#reproducing-the-results)):

- **988 canonical states visited** out of a theoretical maximum of 1,000 —
  the discretization is now sized *right* for tabular learning: dense enough
  that the table saturates instead of staying permanently sparse, coarse
  enough that it saturates at all.
- **Epsilon hits its floor (0.05) at episode 128**, thanks to per-step decay
  — exploitation starts almost immediately instead of after thousands of
  episodes.
- **207 wins out of 6,000 episodes** overall, but the growth is front-loaded:
  0 → 178 wins in the first 3,000 episodes, then only 178 → 207 in the
  remaining 3,000 — a clear plateau (see below).
- **States-learned climbs steeply through the first ~1,500 episodes** (0 →
  ~870), then asymptotes toward the theoretical maximum, reaching 920 by
  episode 2,000 and 980+ by episode 5,181 — the long tail is the agent
  finding increasingly rare corner-case states, not new learning capacity.
- **Peak episode reward: 1,166**, consistent with a full clear (50 bricks ×
  20 + 100 win bonus + paddle-hit/shaping reward, minus frame penalties) — a
  useful sanity check that the reward accounting is correct.

### The plateau, honestly

Win-rate growth clearly slows after episode ~3,000 rather than continuing to
climb. Two likely causes, both testable:

1. **`epsilon_min = 0.05` never goes away.** Even a fully-converged optimal
   policy still takes a random action 5% of the time, and over a ~300+ step
   episode, the probability of *at least one* mistimed random move near a
   paddle-contact frame is high. This puts a ceiling on achievable win rate
   that has nothing to do with policy quality.
2. **30px landing-offset bins are coarser than paddle control resolution**
   (`PADDLE_SPEED = 8px/step`). The agent can only aim for the right *bin*,
   not the right pixel, which limits how tight its positioning can get near
   the paddle's edges.

Both are called out explicitly in [Roadmap](#roadmap) rather than papered
over — the plateau is a real, reproducible finding, not a bug in this
write-up.

## Lessons Learned

- **Domain-informed features beat generic discretization.** Going from raw
  `(ball_x, ball_y, dx, dy)` to `predicted_landing_x` did more for state-space
  reduction than any amount of bin-width tuning could have.
- **Symmetry folding is close to a free lunch.** No information was lost,
  implementation cost was one `canonicalize()` method in the agent, and it
  roughly halved the effective table size.
- **Direction almost always matters more than magnitude** for a control
  problem like this — the 9-bin velocity axes were the single largest
  contributor to the original state-space blowup, and dropping them to
  ±1 direction cost essentially nothing in policy quality.
- **A saturating Q-table is a good diagnostic.** Watching `len(agent.q)`
  plateau near the theoretical canonical maximum is a much stronger signal
  that the discretization is well-sized than any single reward number.
- **Report plateaus, don't hide them.** A flat win-rate curve after the
  early gains is a specific, actionable finding (see above) — smoothing it
  out of the narrative would have thrown away the most useful part of the
  experiment.

## Reproducing the Results

```bash
pip install matplotlib   # only needed for the plotting script itself
python scripts/plot_training.py               # fresh 6,000-episode run + chart
python scripts/plot_training.py --episodes 2000
```

This regenerates `assets/training_curves.png` (and `assets/training_log.json`,
not committed to the repo) exactly as shown above. If you already have a log
from a previous run, `--from-log assets/training_log.json` replots it without
retraining.

## Roadmap

- Anneal `epsilon` to a much lower floor (or 0) specifically during
  evaluation runs used for win-rate measurement, to separate "policy
  quality" from "exploration noise" in the reported number.
- Try a narrower `LANDING_OFFSET_BIN` now that the other three dimensions
  are cheap, to test whether binning resolution — not exploration noise —
  is the plateau's actual cause.
- Compare against SARSA and expected-SARSA on the same state representation.
- Tile coding / linear function approximation as a non-tabular baseline,
  to quantify what the discretization is still leaving on the table.

## License

[MIT](LICENSE) © 2026 Muhammad Safeer
