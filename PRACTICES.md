# PRACTICES.md — Engineering Practices: How a Professional Would Run This Project

`SYLLABUS.md` teaches you the ML/RL concepts. `GLOSSARY.md` is your notation
reference. This file is different: it's the layer of **engineering
discipline** that separates "I followed a tutorial" from "I built and
validated something I can defend in an interview." None of this changes
the 29-day plan or adds new algorithms — it changes *how* you work through
the days you already have. Adopt these from Day 1 onward if you can; it's
fine to retrofit them onto days you've already finished.

---

## 1. Tests, Not Print Statements

Every day's "Sanity Check" in `SYLLABUS.md` is currently a script you run
and eyeball. The upgrade costs almost nothing: the exact same `assert`
lines, just wrapped in a function `pytest` can discover and run
automatically.

```python
# tests/test_day05_dense_layer.py
import numpy as np
from nn_from_scratch.layers import Dense

def test_dense_forward_shape():
    layer = Dense(input_dim=5, output_dim=3)
    X = np.random.randn(4, 5)
    out = layer.forward(X)
    assert out.shape == (4, 3)
```

Create one `tests/test_dayNN_<topic>.py` file per day (reuse that day's
Sanity Check assertions almost verbatim), then before every commit:

```bash
pytest           # runs every test file under tests/, reports pass/fail
pytest -v        # verbose: lists each test by name
```

By Day 29 you have a real, growing test suite — not "I think this works"
but "here are 29 automated checks proving it does." This is the single
most visible signal in the repo that separates a tutorial-follower from an
engineer, and it costs you maybe 2 extra minutes per day.

## 2. Mutation-Test Your Own Verification (Day 12 especially)

A test suite that never fails is suspicious — how do you know it would
actually *catch* a bug if one existed? Professionals periodically inject a
deliberate bug and confirm their tests catch it; this is called **mutation
testing**, and it's worth doing by hand at least once in this course.

**Do this on Day 12, right after your gradient check first passes:**
1. Deliberately break `Dense.backward()` — e.g. change
   `grad_input = grad_output @ self.W.T` to
   `grad_input = grad_output @ self.W` (drop the `.T`).
2. Re-run your gradient check. It should now **fail loudly** with a large
   relative error.
3. Revert the change, confirm it passes again.

If your gradient check *didn't* catch the deliberate bug, your
verification wasn't actually verifying anything — fix the check itself
before trusting it on real code. This single exercise teaches you more
about what "testing" actually means than reading about it ever would.

## 3. A Decision Log (Lightweight ADRs)

Real engineering teams write "Architecture Decision Records" — a few
sentences, at each meaningful fork, explaining *why* one option was chosen
over the alternatives. Create `DECISIONS.md` and add an entry at each of
these natural forkpoints:

```markdown
## Day 18 — Why REINFORCE instead of DQN?
Chose REINFORCE (policy gradient) over DQN (value-based) because the
action space is small and discrete (3 actions), episodes are short, and
REINFORCE's direct policy representation maps cleanly onto "sample an
action from a probability distribution," which I'd already built the
intuition for via Day 19's probability lesson. Tradeoff: REINFORCE is
higher-variance and sample-inefficient compared to DQN — acceptable here
given Pong's short episodes and fast simulation speed.

## Day 24 — Why a frozen opponent snapshot instead of two live networks?
Two simultaneously-updating copies chase a moving target and never
converge reliably (see Day 24's lesson). A frozen snapshot, updated only
when win rate crosses 60%, gives a stable curriculum instead.
```

This costs 5 minutes per entry and is exactly what a technical interviewer
will ask about — "walk me through a design decision and what you'd do
differently" is a near-universal interview question, and you'll have the
answer already written down, dated, in your own words.

## 4. Reproducibility as a Habit

You seeded `np.random` once, as a Day 2 exercise. Make it a standing habit
instead of a one-off: create `utils/seed.py`:

```python
import random
import numpy as np
import torch

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
```

Call `set_seed(42)` at the top of every training script from Day 15
onward. Any result in your `README.md` should be reproducible by anyone
who clones your repo and re-runs the same script — "it worked once on my
machine" is not a claim a professional result stands on.

## 5. A Lightweight Experiment Log

Starting Day 17 (optimizers) and definitely by Day 23 (REINFORCE
convergence), you'll be trying different hyperparameters (learning rate,
`gamma`, hidden layer size). Don't just overwrite the previous run's
numbers in your head — log them. A single `experiments.csv` appended to
after every meaningful run:

```csv
date,day,script,lr,gamma,hidden_dim,episodes,final_winrate,notes
2025-01-15,23,train_reinforce.py,0.001,0.99,32,5000,0.42,baseline
2025-01-15,23,train_reinforce.py,0.0003,0.99,32,5000,0.51,lower lr -- smoother curve
```

This is a tiny step from pandas (which you already know) and turns "I
tried a few things" into an actual ablation table you can paste into your
README — real evidence of systematic experimentation rather than random
fiddling.

## 6. Calibrate Against a Reference Implementation

After Day 18 (PyTorch behavior cloning) and again after Day 23 (REINFORCE
convergence), spend 20 minutes skimming a well-regarded reference
implementation — **CleanRL**'s `reinforce.py`, or **Spinning Up**'s
VPG implementation are both free, readable, and solve a similar problem.
You are NOT copying code — you're asking "is my win rate / convergence
speed / loss behavior in the right ballpark, or do I have a silent bug
that still technically runs without crashing?" A network that runs without
errors but learns 10x slower than it should is a bug you'd never catch
from your own code alone; comparing against a known-good reference is
how you catch it.

## 7. The Rubber-Duck Habit

Day 28's lesson already names this: "can you explain, out loud, what every
function does and why, without looking anything up?" Do this at the end of
every week (every ~5 days), not just once at the end. If you can't explain
a piece of your own code out loud in plain English, that's the clearest
possible signal of which day to revisit before moving forward.

## 8. Nice-to-Haves a Code Review Would Flag (Optional, Not Required)

These are genuinely optional — don't let them block progress through
`SYLLABUS.md` — but worth knowing they exist:
- **Docstrings** on every function (one line: what it does, what it takes,
  what it returns).
- **Type hints** (`def forward(self, X: np.ndarray) -> np.ndarray:`) —
  the Module Interface Contracts in `SYLLABUS.md` already give you these
  signatures; copying them into your actual function definitions is a
  5-second win.
- **Keeping functions short** — if a function is pushing past ~30 lines,
  it's often a sign it's doing two things that could be split in two.

None of these change whether your code *works*. They change how fast
someone else (or you, in six months) can trust and extend it — which is
most of what "production-quality" actually means in practice.
