# 29-Day Master Blueprint: ML + Neural Network Internals, via a Self-Improving Pong AI

**Format:** ~4 hours/day × 29 days ≈ 110-115 hours total, self-paced.
It's completely fine if some days take longer — this plan assumes total
beginner status in ML and builds every concept from the ground up. Each day
pairs **one Lesson** (reading/study) with **one Assignment** (coding) — like
a university course where a lecture is immediately followed by a problem
set. All 29 assignments, done in order, assemble into one finished GitHub
repo: a Pong AI that starts as a hand-written NumPy backprop engine and
ends as a self-improving PyTorch policy-gradient agent that learns live
against you.

**Companion file:** `GLOSSARY.md` in this same repo holds every math symbol,
ML/RL term, and NumPy/PyTorch/Git cheat sheet used across all 29 days — keep
it open in a second tab. This file (`SYLLABUS.md`) is lessons + assignments
only.

This file covers **Days 1–10** (foundations: ML overview, NumPy, linear
algebra, the Pong env, neurons, activations, losses, network composition,
calculus, and the chain rule). Reply "Continue" for Days 11–20, then again
for Days 21–29.

---

## 0. Repository Folder Structure

```
pong-ai-portfolio/
├── env/
│   └── pong_env.py              # DONE — provided, you don't need to edit it
├── data/
│   └── logged_games.npz         # generated on Day 13
├── nn_from_scratch/
│   ├── activations.py           # Day 6
│   ├── losses.py                # Day 7
│   ├── layers.py                # Day 5, Day 11
│   ├── network.py               # Day 8, Day 11
│   └── grad_check.py            # Day 12
├── models/
│   └── pytorch_mlp.py           # Day 16
├── training/
│   ├── random_agent_benchmark.py   # Day 4
│   ├── numpy_warmup.py             # Day 2
│   ├── linear_algebra_warmup.py    # Day 3
│   ├── calculus_warmup.py          # Day 9
│   ├── chain_rule_practice.py      # Day 10
│   ├── xor_test.py                 # Day 12
│   ├── log_data.py                 # Day 13
│   ├── data_utils.py               # Day 14
│   ├── train_numpy_nn.py           # Day 15
│   ├── optimizer_comparison.py     # Day 17
│   ├── train_imitation_pytorch.py  # Day 18
│   └── probability_warmup.py       # Day 19
├── utils/
│   ├── plotting.py               # Day 12
│   └── checkpoint.py             # Day 18
├── checkpoints/                  # saved weights go here
├── SYLLABUS.md                   # lessons + assignments (this file)
├── GLOSSARY.md                   # notation & cheat sheets (companion file)
├── README.md                     # update as you go
└── requirements.txt              # numpy, pygame, torch, matplotlib, pandas
```

> **Git habit (see `GLOSSARY.md` §5 for the exact commands):**
> `git add -A && git commit -m "..." && git push` at the end of **every
> single day**, even on days with no new project file (some early days
> produce only a warm-up script, and that's still worth committing).

---

## 1. Module Interface Contracts (read once now, refer back daily)

These signatures are fixed for the whole course — once you write a function
to this spec, every later day's code plugs into it without modification.

### `env/pong_env.py` — ALREADY DONE FOR YOU
```python
class PongEnv:
    def __init__(self, render=False, opponent_policy="bot", bot_difficulty=0.9, seed=None)
    def reset(self) -> np.ndarray                       # shape (5,)
    def get_state(self, side="right") -> np.ndarray      # shape (5,)
    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]
        # returns (next_state (5,), reward, done, info)
    def render(self) -> None
    def close(self) -> None

ACTION_STAY, ACTION_UP, ACTION_DOWN = 0, 1, 2
```

### `nn_from_scratch/layers.py` (Day 5, Day 11)
```python
class Dense:
    def __init__(self, input_dim: int, output_dim: int)
    def forward(self, X: np.ndarray) -> np.ndarray
        # X: (N, input_dim)  ->  returns (N, output_dim)
    def backward(self, grad_output: np.ndarray) -> np.ndarray
        # grad_output: (N, output_dim) -> returns grad_input (N, input_dim)
        # ALSO stores self.dW (input_dim, output_dim) and self.db (output_dim,)
```

### `nn_from_scratch/activations.py` (Day 6)
```python
def relu(x: np.ndarray) -> np.ndarray
def relu_grad(x: np.ndarray) -> np.ndarray
def sigmoid(x: np.ndarray) -> np.ndarray
def sigmoid_grad(x: np.ndarray) -> np.ndarray
def softmax(x: np.ndarray) -> np.ndarray      # x: (N, C) -> row-wise probabilities (N, C)
```

### `nn_from_scratch/losses.py` (Day 7)
```python
def mse_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float
def mse_loss_grad(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray   # same shape as y_pred
def cross_entropy_loss(probs: np.ndarray, y_true_onehot: np.ndarray) -> float
def softmax_cross_entropy_grad(probs: np.ndarray, y_true_onehot: np.ndarray) -> np.ndarray
    # the combined dL/dz shortcut for softmax+CE: (probs - y_true_onehot) / N
```

### `nn_from_scratch/network.py` (Day 8, Day 11)
```python
class NeuralNetwork:
    def __init__(self, layer_sizes: list[int], output_activation: str = "softmax")
        # e.g. layer_sizes=[5, 16, 3] -> Dense(5,16) -> ReLU -> Dense(16,3) -> softmax
    def forward(self, X: np.ndarray) -> np.ndarray         # (N, input_dim) -> (N, output_dim)
    def backward(self, X: np.ndarray, y_true_onehot: np.ndarray) -> float   # returns scalar loss
    def train_step(self, X: np.ndarray, y_true_onehot: np.ndarray, lr: float) -> float  # returns loss
    def predict(self, X: np.ndarray) -> np.ndarray          # (N,) of class indices
```

### `nn_from_scratch/grad_check.py` (Day 12)
```python
def numerical_gradient(network: NeuralNetwork, X: np.ndarray, y_true: np.ndarray,
                        param_array: np.ndarray, epsilon: float = 1e-5) -> np.ndarray
    # returns numerically-estimated gradient, same shape as param_array
def relative_error(analytic: np.ndarray, numeric: np.ndarray) -> float
```

### `models/pytorch_mlp.py` (Day 16)
```python
class PongPolicyNet(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 32, output_dim: int = 3)
    def forward(self, x: torch.Tensor) -> torch.Tensor
        # x: (N, 5) -> raw logits (N, 3), NOT softmax-ed
```

### `utils/plotting.py` (Day 12, reused later)
```python
def plot_loss_curve(losses: list[float], save_path: str, title: str = "Training Loss") -> None
def plot_winrate(winrates: list[float], save_path: str, title: str = "Win Rate") -> None
```

### `utils/checkpoint.py` (Day 18, reused later)
```python
def save_checkpoint(model: "nn.Module", path: str) -> None
def load_checkpoint(model: "nn.Module", path: str) -> "nn.Module"
```

---

## DAY 1 — What Is Machine Learning? Course Map, Repo & Git Setup

### 1. Milestone & GitHub Deliverable
Initialize the full repo skeleton (folders above), drop in the provided
`env/pong_env.py`, save this `SYLLABUS.md` and `GLOSSARY.md`, create
`requirements.txt` and a starter `README.md`, `git init`, and make your
first commit.

```
git commit -m "Day 1: repo skeleton, pong_env integration, course docs"
```

### 2. Lesson

**📘 Lesson (read this first):**
**Machine learning**, at its core, is a different way of writing programs.
Traditional programming is: you write explicit rules (`if ball_y >
paddle_y: move down`), and the computer applies them. Machine learning
flips this: you give the computer *examples* (data) and let it *discover*
the rules itself, by adjusting internal numbers until its predictions match
reality as closely as possible. This course builds exactly one such
rule-discovering system, piece by piece, and proves at every stage that it
actually works.

There are three broad families of ML, and this course deliberately walks
through two of them in order:

- **Supervised learning**: you have labeled examples — `(input, correct
  answer)` pairs — and the model learns to predict the answer from the
  input. Classifying emails as spam/not-spam, or (as you'll do in Days 5-18)
  predicting "what action should I take given this Pong state" by copying a
  bot's recorded decisions, are both supervised learning.
- **Unsupervised learning**: there's no "correct answer" given at all — the
  model finds structure or patterns in data on its own (e.g. grouping
  similar customers together). This course doesn't use this family, but
  it's worth knowing it exists as the third major branch.
- **Reinforcement learning (RL)**: there's no labeled "correct answer" per
  step either, but there IS a reward signal from an environment, and the
  model learns, through trial and error, which actions lead to good
  long-term outcomes. Days 19-29 build exactly this — your Pong agent will
  eventually learn purely from winning and losing points, with no one ever
  telling it "the correct move here was X."

A **neural network** is not a fourth category — it's a flexible
*tool* (a function with many adjustable numbers) that can be trained under
any of the three paradigms above. This course uses one consistent neural
network design throughout and trains it first under supervised learning
(Days 5-18), then under reinforcement learning (Days 19-29) — same
underlying math, different training signal.

**The 29-day map, at a glance:**
- **Days 2-10 — Foundations.** NumPy, linear algebra, the Pong environment,
  neurons, activations, losses, composing a full network, calculus, and the
  chain rule. No training happens yet — you're building and understanding
  the pieces.
- **Days 11-18 — Phase 1: Supervised Learning.** Hand-written
  backpropagation (verified by gradient checking), behavior-cloning a
  rule-based bot, first in raw NumPy, then rebuilt in PyTorch.
- **Days 19-29 — Phase 2: Reinforcement Learning.** Policy gradients
  (REINFORCE) learned from reward alone, stable self-play against frozen
  snapshots, and a final `play.py` that keeps learning live — against
  itself, the bot, or you.

### 3. Assignment
- Install Python dependencies: `pip install -r requirements.txt` (contents:
  `numpy`, `pygame`, `torch`, `matplotlib`, `pandas`).
- Create the folder structure from Section 0 above inside a new PyCharm
  project called `pong-ai-portfolio`.
- Drop the provided `env/pong_env.py` into `env/`, and confirm it runs:
  `python env/pong_env.py` should open a window where arrow keys move your
  paddle against the built-in bot.
- Save this `SYLLABUS.md` and the companion `GLOSSARY.md` at the repo root.
- Write a short `README.md` stub: project title, one-line description, and
  a "Progress Log" heading you'll append one bullet to every day.
- `git init`, create a `.gitignore` (ignore `__pycache__/`, `*.pyc`,
  `checkpoints/*.pt`), then your first commit.

**🔗 Further resources (optional, pick what helps):**
- **Google's "Introduction to Machine Learning" crash-course page** —
  skim the "Framing" and "ML vs. traditional programming" sections.
- **3Blue1Brown's Neural Networks playlist**, episode 1's first 3-4 minutes
  only — just the framing of "what are we even trying to build," you'll
  come back to the rest of this video on Day 5.

**✅ Concept Check:**
1. What's the key difference between traditional programming and machine
   learning?
2. Which of the three ML paradigms will the bulk of Days 5-18 use, and
   which will Days 19-29 use?
3. Is a neural network itself a learning paradigm (like supervised vs. RL),
   or something else?

<details><summary>Click to check your answers</summary>

1. Traditional programming: a human writes explicit rules for the computer
   to follow. Machine learning: the computer is given data/examples and
   adjusts internal numbers to discover the rules itself.
2. Days 5-18 use supervised learning (learning to copy a bot's recorded
   decisions from labeled state→action examples). Days 19-29 use
   reinforcement learning (learning from win/loss reward alone, no labeled
   "correct" action given).
3. It's a tool/function with adjustable numbers — it can be trained under
   any paradigm. This course trains the *same* network design first under
   supervised learning, then under reinforcement learning.

</details>

---

## DAY 2 — NumPy Foundations (Deep Dive)

### 1. Milestone & GitHub Deliverable
`training/numpy_warmup.py`, fully solved and passing its own asserts.

```
git commit -m "Day 2: NumPy foundations — arrays, shapes, broadcasting, axes"
```

### 2. Lesson

**📘 Lesson (read this first):**
A Python `list` like `[1, 2, 3]` can hold anything, is slow for math, and
has no concept of "shape." A NumPy **array** (`np.ndarray`) is a grid of
numbers, all the same type, that supports fast math on the *whole grid at
once* instead of writing `for` loops. This single idea — "operate on the
whole array, don't loop" — is called **vectorization**, and it's the reason
every ML library (NumPy, PyTorch, TensorFlow) is built around array-like
objects instead of plain lists. Every layer you build from Day 5 onward is,
underneath, just a handful of these array operations.

```python
import numpy as np

a = np.array([1, 2, 3])            # a 1-D array: a VECTOR, shape (3,)
b = np.array([[1, 2], [3, 4]])     # a 2-D array: a MATRIX, shape (2, 2)
print(a.shape)   # (3,)
print(b.shape)   # (2, 2)  -- (rows, columns)

zeros = np.zeros((2, 3))                 # a 2x3 array of all 0.0
rand  = np.random.randn(2, 3)            # a 2x3 array of random numbers (~N(0,1))
np.random.seed(42)                       # makes "random" results reproducible run-to-run
```

**Shape** is the single most important concept to get comfortable with —
nearly every bug you'll hit from Day 5 onward is some version of "I
expected shape `(N, 5)` but got `(5, N)`." Build the habit now: before
writing any operation, ask "what shape do I have, what shape do I want?"

**Indexing/slicing** works like Python lists, but with commas for multiple
dimensions:
```python
b[0]        # first row: array([1, 2])
b[:, 0]     # first COLUMN: array([1, 3])   <- the colon means "all rows"
b[0, 1]     # single element: 2
```

**Element-wise vs. matrix multiply** — this trips up every beginner at
least once, and you'll rely on the distinction constantly starting Day 5:
```python
x = np.array([1, 2, 3])
y = np.array([10, 20, 30])
x * y        # ELEMENT-WISE: array([10, 40, 90])  -- multiplies position-by-position
x @ y        # DOT PRODUCT / matrix multiply: 140  -- a single number (full math in Day 3)
```
`*` always multiplies matching positions together. `@` performs proper
matrix multiplication — a fundamentally different operation that *sums
things up*.

**Broadcasting** lets NumPy apply an operation between arrays of different
shapes by "stretching" the smaller one, under specific rules. The case
you'll use constantly: adding a 1-D bias vector of shape `(output_dim,)` to
a 2-D matrix of shape `(N, output_dim)` — NumPy automatically adds the bias
to *every row*:
```python
X = np.zeros((4, 3))          # 4 examples, 3 features each
bias = np.array([1, 2, 3])    # shape (3,)
X + bias   # bias is added to EVERY ROW -> shape stays (4, 3)
```
This is exactly why Day 5's `Dense.forward` can write `X @ self.W + self.b`
for an entire batch in one line, with no loop over examples.

**The `axis` parameter** controls which direction an operation collapses
along — another near-universal beginner confusion point:
```python
m = np.array([[1, 2, 3], [4, 5, 6]])   # shape (2, 3)
m.sum(axis=0)   # sums DOWN each column -> array([5, 7, 9]),       shape (3,)
m.sum(axis=1)   # sums ACROSS each row  -> array([6, 15]),         shape (2,)
```
Mental trick: `axis=0` collapses rows (one number per *column* survives);
`axis=1` collapses columns (one number per *row* survives). This is exactly
what Day 11's `grad_output.sum(axis=0)` does to compute a bias gradient —
it sums across every example in the batch, leaving one number per output
neuron.

**Reshape and concatenate**, two more operations you'll use when preparing
data (Day 13+):
```python
a = np.arange(6)            # array([0,1,2,3,4,5]), shape (6,)
a.reshape(2, 3)              # reinterpret as shape (2, 3), same underlying data
np.concatenate([x, y])       # stick two arrays together end-to-end
```

### 3. Assignment
`training/numpy_warmup.py` — every line here is something you'll lean on
starting Day 5:

```python
import numpy as np

# TODO 1: create a 1-D array `v` containing [2, 4, 6] and print its shape
# TODO 2: create a 2-D array `M` of shape (3, 2) containing any numbers you like
# TODO 3: compute `v @ M` -- check the output shape matches what you'd expect
#         from "(3,) dot-producted against each of M's 2 columns" -> shape (2,)
# TODO 4: compute M.sum(axis=0) and M.sum(axis=1) separately, and by hand
#         verify axis=0 gives one number per COLUMN, axis=1 one per ROW
# TODO 5: create a (4, 3) array of zeros, add a (3,) bias vector to it with
#         plain `+`, and confirm every one of the 4 rows changed identically
# TODO 6: use np.random.seed(0), generate np.random.randn(2,2) TWICE in a row
#         (re-seeding before the second call) and confirm both calls give
#         IDENTICAL output -- this is what "reproducible randomness" means
```

**Sanity Check:**
```python
assert v.shape == (3,)
assert (v @ M).shape == (2,)
print("Day 2 OK -- shapes, matrix multiply, broadcasting, and axis all click.")
```

**🔗 Further resources (optional, pick what helps):**
- **NumPy official "Absolute Beginners" guide** (numpy.org/doc/stable/user/absolute_beginners.html)
  — read the "Array basics" and "Broadcasting" sections.
- **"NumPy Broadcasting" visual explainer** — search for one of the many
  diagram-based blog posts; seeing broadcasting drawn out as grids helps far
  more than text alone for most beginners.

**✅ Concept Check:**
1. What's the difference between `*` and `@` on two NumPy arrays?
2. For a `(2, 3)` array, what shape does `.sum(axis=0)` produce, and what
   does `.sum(axis=1)` produce?
3. Why does `np.random.seed(42)` matter for this course's reproducibility?

<details><summary>Click to check your answers</summary>

1. `*` multiplies matching positions element-by-element; `@` performs a
   proper matrix multiply / dot product, which sums products together into
   fewer numbers.
2. `.sum(axis=0)` collapses rows, giving shape `(3,)` (one number per
   column). `.sum(axis=1)` collapses columns, giving shape `(2,)` (one
   number per row).
3. It makes "random" number generation deterministic — the same seed always
   produces the same sequence of "random" numbers, which is essential if
   you (or anyone checking your work) need to reproduce a result exactly.

</details>

---

## DAY 3 — Linear Algebra Foundations: Vectors, Dot Products, Matrices

### 1. Milestone & GitHub Deliverable
`training/linear_algebra_warmup.py`, computing dot products and matrix
multiplies two ways (a manual loop AND NumPy's `@`) to build trust that they
agree.

```
git commit -m "Day 3: linear algebra foundations — dot products and matrix multiply"
```

### 2. Lesson

**📘 Lesson (read this first):**
A **vector** is just a list of numbers — think of it as a point in space, or
a list of features. Your Pong state `[ball_x, ball_y, ball_vx, ball_vy,
paddle_y]` is a 5-dimensional vector: five numbers describing one moment of
the game.

The **dot product** of two same-length vectors multiplies matching entries
and adds up the results:
```
[1, 2, 3] · [10, 20, 30] = (1×10) + (2×20) + (3×30) = 10 + 40 + 90 = 140
```
Intuition: the dot product measures "how much do these two vectors point in
the same direction / how aligned are they." Two vectors pointing in very
similar directions produce a large positive dot product; two pointing in
opposite directions produce a large negative one; two at right angles to
each other produce exactly zero. In a neural network, one of the two
vectors is the input, and the other is one neuron's learned weights — the
dot product is literally "how strongly does this input match the pattern
this neuron has learned to look for."

A **matrix** is a grid of numbers — think of it as *many* weight-vectors
stacked side by side, one per neuron. Multiplying a vector by a matrix
(`vector @ matrix`) computes *every neuron's dot product at once*. Worked by
hand, for a `1x2` vector times a `2x2` matrix:
```
x = [5, 6]        (a row vector, shape (1,2))

      [1, 2]
W =   [3, 4]      (shape (2,2))

x @ W = [ (5×1 + 6×3),  (5×2 + 6×4) ] = [23, 34]
```
Each output number is one dot product between `x` and one *column* of `W`.
For matrix multiplication to be valid at all, shapes must align: `(a, b) @
(b, c) -> (a, c)` — the inner dimensions (`b` and `b`) must match, and they
"cancel out," leaving the outer dimensions as the result's shape. This rule
is worth memorizing outright, because it's the single fastest way to debug
a shape-mismatch error: write out the two shapes side by side and check the
inner numbers agree.

Scale this up to a `(N, input_dim) @ (input_dim, output_dim)` matrix
multiply (N *rows* of input instead of just one) and you have exactly Day
5's `Dense.forward`'s `X @ self.W` — N examples, each run through every
neuron's dot product, all in one operation, with the result landing on
shape `(N, output_dim)`.

Two more pieces of vocabulary you'll see constantly: the **transpose**
(`W.T`) flips a matrix's rows and columns — a `(5, 16)` matrix becomes
`(16, 5)`. You'll use this starting Day 11, when backpropagation needs to
"undo" a matrix multiply by multiplying by the *transposed* weight matrix.
The **identity matrix** (`np.eye(n)`) is a square matrix with `1`s down the
diagonal and `0`s everywhere else — multiplying anything by it changes
nothing, the matrix equivalent of multiplying a number by 1. You already
used it on Day 2 conceptually; you'll use `np.eye(3)[labels]` for one-hot
encoding starting Day 13.

### 3. Assignment
`training/linear_algebra_warmup.py`:
```python
import numpy as np

# TODO 1: write a function `manual_dot(a, b)` that computes the dot product
#         of two 1-D arrays using a plain Python `for` loop (sum of a[i]*b[i])
# TODO 2: compare it against NumPy's `a @ b` for a few different vectors --
#         confirm they always agree (within floating-point tolerance)
# TODO 3: write a function `manual_matmul(A, B)` that computes matrix
#         multiplication using THREE nested for loops (over rows of A,
#         columns of B, and the shared inner dimension) -- this is slow,
#         that's the point: it makes visible exactly what `A @ B` is doing
# TODO 4: compare manual_matmul(A, B) against A @ B for a small (2,3) and
#         (3,2) pair of matrices -- confirm the results match
# TODO 5: pick two matrices with MISMATCHED inner dimensions (e.g. shapes
#         (2,3) and (2,4)) and try A @ B -- read the error NumPy raises,
#         and in a comment explain in your own words why it failed
```

**Sanity Check:**
```python
import numpy as np
a, b = np.array([1., 2., 3.]), np.array([4., 5., 6.])
assert np.isclose(manual_dot(a, b), a @ b)
A, B = np.random.randn(2, 3), np.random.randn(3, 2)
assert np.allclose(manual_matmul(A, B), A @ B)
print("Day 3 OK -- your manual dot product and matmul agree with NumPy's.")
```

**🔗 Further resources (optional, pick what helps):**
- **3Blue1Brown — "Essence of Linear Algebra," Chapter 3 (Linear
  transformations and matrices)** — the visual, geometric framing of
  "a matrix is a function that transforms vectors" is one of the best
  intuition-builders available, free, anywhere.
- **Khan Academy — "Vectors and matrices" unit** — if you want structured
  practice problems rather than just video, this unit has both explainer
  videos and exercises.

**✅ Concept Check:**
1. What does the dot product of two vectors intuitively measure?
2. For matrix shapes `(N, 5)` and `(5, 16)`, what is the resulting shape of
   their matrix product, and why must the "5"s match?
3. What does `W.T` do, and which upcoming day will you need it for?

<details><summary>Click to check your answers</summary>

1. How aligned/similar in direction the two vectors are — a large positive
   value means they point similarly, near-zero means they're roughly
   perpendicular/unrelated, negative means they point in opposing
   directions.
2. The result is `(N, 16)`. The inner dimensions (`5` and `5`) must match
   because matrix multiplication pairs up each row of the first matrix with
   each *column* of the second, entry by entry — if the lengths don't
   match, there's nothing to pair.
3. It transposes the matrix, swapping rows and columns. You'll need it on
   Day 11, where backpropagation "undoes" a forward-pass matrix multiply by
   multiplying by the transposed weight matrix.

</details>

---

## DAY 4 — RL Vocabulary, the Pong Env & the Random-Agent Baseline

### 1. Milestone & GitHub Deliverable
`training/random_agent_benchmark.py` that plays many episodes with a random
policy and prints the average win rate — your **baseline to beat** for the
rest of the course.

```
git commit -m "Day 4: RL vocabulary + random agent baseline benchmark"
```

### 2. Lesson

**📘 Lesson (read this first):**
Recall from Day 1 that reinforcement learning has no labeled "correct
answer" per step — instead it has five recurring pieces of vocabulary, and
Pong makes every one of them concrete immediately. The **environment** is
the game itself (`PongEnv`) — it owns the ball, the paddles, and the rules.
The **agent** is whoever is deciding what to do (right now: a coin flip;
later: your neural network). At every tick, the agent looks at the
**state** — the 5 numbers `[ball_x, ball_y, ball_vx, ball_vy, paddle_y]`
you've already seen described as a vector on Day 3 — and picks an
**action** from `{0=stay, 1=up, 2=down}`. The environment then moves
everything forward one frame and hands back a **reward**: `0` most of the
time, `+1` the instant the opponent misses, `-1` the instant *you* miss.
One full point, from serve to someone missing, is an **episode**. The
**policy** is just the rule the agent uses to turn a state into an action —
`random.choice(ACTIONS)` is a (very bad) policy, and a trained neural
network is a (hopefully much better) one.

Mathematically, the entire goal of RL in one sentence: *find the policy
that maximizes the expected sum of rewards per episode.* ("Expected" here
is the probability term from `GLOSSARY.md` — the long-run average outcome
if you played many, many episodes.) Today you measure the expected reward
of the worst possible policy (random) so you have a real number to beat for
the rest of the course.

### 3. Assignment
- Confirm `env/pong_env.py` runs: `python env/pong_env.py` opens a window
  where arrow keys move your paddle against the bot.
- Write `training/random_agent_benchmark.py`:
  ```python
  from env.pong_env import PongEnv, ACTIONS
  import random

  def run_random_agent(num_episodes=50, render=False):
      env = PongEnv(render=render, opponent_policy="bot")
      results = []
      # TODO: for each episode, reset(), then loop step(random.choice(ACTIONS))
      # until done=True. Record the reward (+1/-1) for that episode.
      # Return list of rewards.

  if __name__ == "__main__":
      results = run_random_agent(num_episodes=100)
      win_rate = sum(1 for r in results if r > 0) / len(results)
      print(f"Random agent win rate over {len(results)} points: {win_rate:.2%}")
  ```
- This win rate (expect roughly 5-15%, since the bot is decent) is your
  **Day 4 baseline number** — write it into `README.md`'s progress log.
  Every later agent in this course should beat it by an increasing margin.

**Sanity Check:**
```python
assert len(results) == 100
assert all(r in (-1.0, 1.0) for r in results)
print("Day 4 OK -- baseline win rate recorded.")
```

**🔗 Further resources (optional, pick what helps):**
- **Andrej Karpathy — "Deep Reinforcement Learning: Pong from Pixels"**
  (karpathy.github.io/2016/05/31/rl/) — read just the intro section on
  agent/environment/policy/reward/episode vocabulary. Skip the pixel/CNN
  parts for now; you'll come back to the policy-gradient math in this same
  post starting Day 20.
- Skim the **OpenAI Gym `reset`/`step`/`done` API concept** — even without
  installing Gym, know that this pattern is the industry-standard RL
  interface, exactly what `pong_env.py` implements.

**✅ Concept Check:**
1. In this course's reward convention, what does a reward of `-1` mean?
2. What's the difference between an "episode" and a "policy"?
3. Why bother building a random-agent baseline before writing anything
   smart?

<details><summary>Click to check your answers</summary>

1. The agent (right paddle) missed the ball, and the opponent scored.
2. An episode is one full point, from serve to someone missing. A policy is
   the rule the agent uses to turn a state into an action.
3. It gives you a concrete number proving any later, smarter agent is
   actually better than pure chance — without it you'd have no baseline to
   measure real progress against.

</details>

---

## DAY 5 — The Neuron & the Dense Layer (Forward Pass)

### 1. Milestone & GitHub Deliverable
`nn_from_scratch/layers.py` with a working `Dense.forward()` (forward pass
only — no training yet).

```
git commit -m "Day 5: Dense layer forward pass (matrix multiply + bias)"
```

### 2. Lesson

**📘 Lesson (read this first):**
Recall from Day 3 that a matrix multiply pairs every row of one matrix with
every column of another, computing many dot products at once. A single
artificial **neuron** does one tiny thing: it computes the dot product
between its inputs and its learned **weights**, then adds one more
free-floating number (the **bias**) that lets it shift its answer up or
down regardless of the input. For 3 inputs `x1, x2, x3` with weights `w1,
w2, w3` and bias `b`, that's `z = w1*x1 + w2*x2 + w3*x3 + b` — a dot product
plus a constant, exactly the operation you hand-coded in `manual_dot` on
Day 3.

A **layer** is just many neurons computing this in parallel, each with its
own weights. Instead of looping over neurons one at a time, we stack every
neuron's weights into the *columns* of one matrix `W` (shape `[input_dim,
output_dim]`) and compute the entire layer in one shot: `Z = X @ W + b`.
Recall from Day 2 that the extra trick here is the **batch dimension**:
instead of feeding one Pong state at a time, we feed `X` as `(N,
input_dim)` — N rows, one per example — so the exact same matrix multiply
processes N states simultaneously, and the bias vector `b` is added to
every row via the broadcasting you practiced on Day 2. That's why
`Dense.forward` returns shape `(N, output_dim)`: one row of outputs per
input row. There is no other machinery hiding here — a "layer" is a matrix
multiply plus a vector addition, full stop, built entirely from the
NumPy and linear-algebra foundations of Days 2-3.

### 3. Assignment
- `Dense.__init__` — initialize `self.W` with small random values (e.g.
  `np.random.randn(input_dim, output_dim) * 0.1`) and `self.b` as zeros of
  shape `(output_dim,)`.
- `Dense.forward(X)`:
  - `# TODO: cache X as self.input (you'll need it for backward on Day 11)`
  - `# TODO: compute Z = X @ self.W + self.b`
  - `# TODO: cache Z as self.Z too (also needed for backward on Day 11)`
  - `# TODO: return Z`
- Leave `backward()` as `pass` for now — Day 11 implements it.

**Sanity Check:**
```python
import numpy as np
from nn_from_scratch.layers import Dense
layer = Dense(input_dim=5, output_dim=3)
X = np.random.randn(4, 5)   # batch of 4 fake Pong states
out = layer.forward(X)
assert out.shape == (4, 3), f"expected (4,3), got {out.shape}"
print("Day 5 OK -- forward pass shape correct:", out.shape)
```

**🔗 Further resources (optional, pick what helps):**
- **3Blue1Brown — "But what IS a neural network?"** (Neural Networks ep. 1,
  ~19 min) — focus on the part showing a layer as `output = weights · input
  + bias`.
- **CS231n notes, "Modeling one neuron"** (cs231n.github.io/neural-networks-1/).

**✅ Concept Check:**
1. Why do we process a whole "batch" of N examples at once instead of
   looping one at a time?
2. For `X` of shape `(N, 5)` feeding into a layer with 16 output neurons,
   what shapes must `W` and `b` be?
3. Why does `Dense.forward` cache `self.input` and `self.Z` before
   returning?

<details><summary>Click to check your answers</summary>

1. Matrix operations on a whole batch are vectorized and far faster than a
   Python loop over individual examples — the exact lesson from Day 2.
2. `W` must be `(5, 16)` and `b` must be `(16,)`, so that `X @ W` produces
   `(N, 16)` and broadcasting adds `b` to every row.
3. `backward()` (Day 11) needs both the original input and the
   pre-activation output later to compute gradients — without caching
   them now, those gradients couldn't be computed afterward.

</details>

---

## DAY 6 — Activation Functions Deep Dive

### 1. Milestone & GitHub Deliverable
`nn_from_scratch/activations.py`, fully implemented with small print
statements proving each function behaves as expected.

```
git commit -m "Day 6: ReLU, sigmoid, and softmax activation functions"
```

### 2. Lesson

**📘 Lesson (read this first):**
Stacking `Z = X@W + b` on top of another plain `Z2 = Z@W2 + b2` is still
mathematically just one big linear function — stacking "lines" on top of
"lines" never produces a curve, no matter how many you stack. **Activation
functions** fix this by squashing each neuron's output through a
non-linear curve before passing it to the next layer.

**ReLU** (`ReLU(x) = max(0, x)`) is the simplest and most common choice
between hidden layers: anything negative becomes exactly 0, anything
positive passes through unchanged.
```
ReLU(-3) = 0     ReLU(0) = 0     ReLU(2.5) = 2.5
```
It's cheap to compute and, in practice, trains very well — it doesn't
saturate (flatten out to near-zero slope) for large positive inputs the way
older activations do, which matters a lot once you compute gradients
starting Day 9.

**Sigmoid** (`sigmoid(x) = 1 / (1 + e^-x)`) squashes any real number into
the range `(0, 1)` — historically very common, now used less often between
hidden layers (because it saturates badly at both extremes, which slows
learning), but still useful whenever you specifically want a single
probability-like output between 0 and 1.
```
sigmoid(0) = 0.5     sigmoid(5) ≈ 0.993     sigmoid(-5) ≈ 0.007
```

**Softmax** is different from the two above — it's only used on a network's
*final* layer, when you want a full probability distribution over multiple
classes (our 3 Pong actions: stay/up/down). Given raw scores ("logits")
like `[2.0, 1.0, 0.1]`, softmax exponentiates each one and divides by the
sum of all three exponentials:
```
exp(2.0)=7.39, exp(1.0)=2.72, exp(0.1)=1.11,  sum = 11.22
softmax = [7.39/11.22, 2.72/11.22, 1.11/11.22] = [0.66, 0.24, 0.10]
```
"66% confident the right move is stay." The three numbers now sum to
exactly 1, exactly the probability-distribution concept from
`GLOSSARY.md`. In code, you'll subtract each row's max value before
exponentiating — this doesn't change the final answer (it cancels out in
the division) but avoids `exp()` overflowing on large inputs, a purely
numerical-stability trick.

### 3. Assignment
`nn_from_scratch/activations.py`:
```python
# TODO: relu(x)        -> np.maximum(0, x)
# TODO: relu_grad(x)   -> (x > 0).astype(float)   [why this works: Day 9-10]
# TODO: sigmoid(x)     -> 1 / (1 + np.exp(-x))
# TODO: sigmoid_grad(x)-> s = sigmoid(x); return s * (1 - s)   [why: Day 9-10]
# TODO: softmax(x)     -> subtract x.max(axis=1, keepdims=True) first,
#                          then exp(x) / exp(x).sum(axis=1, keepdims=True)
```
Don't worry yet about exactly *why* `relu_grad` and `sigmoid_grad` have
those specific formulas — Day 9's calculus refresher and Day 10's chain
rule walkthrough will derive them properly before you use them in
backpropagation on Day 11. For today, just implement them and trust the
formulas; you'll prove them yourself soon.

**Sanity Check:**
```python
import numpy as np
from nn_from_scratch.activations import softmax, relu
probs = softmax(np.array([[1.0, 2.0, 3.0]]))
assert np.isclose(probs.sum(), 1.0), "softmax rows must sum to 1"
assert relu(np.array([-2, 0, 3])).tolist() == [0, 0, 3]
print("Day 6 OK -- softmax sums to 1, ReLU zeroes negatives:", probs)
```

**🔗 Further resources (optional, pick what helps):**
- **CS231n notes, "Commonly used activation functions"**
  (cs231n.github.io/neural-networks-1/).
- Search **"softmax function explained"** for one of the many short visual
  explainers if the worked example above didn't fully click.

**✅ Concept Check:**
1. Why use ReLU between hidden layers instead of no activation at all?
2. Why does `softmax` subtract the row max before exponentiating?
3. Why is softmax only used on the *final* layer, never between hidden
   layers?

<details><summary>Click to check your answers</summary>

1. Without a non-linear activation, stacking multiple linear layers
   mathematically collapses into one single linear function — the network
   could never learn curved/complex decision boundaries (like XOR, Day 8).
2. Purely for numerical stability — large inputs to `exp()` can overflow.
   Subtracting the max doesn't change the final probabilities (it cancels
   out in the division), it just keeps the numbers small during the
   computation.
3. Softmax forces its outputs to sum to exactly 1, which only makes sense
   when you want a probability distribution over final classes — forcing
   that constraint on a hidden layer would needlessly limit what the
   network can represent internally.

</details>

---

## DAY 7 — Loss Functions Deep Dive

### 1. Milestone & GitHub Deliverable
`nn_from_scratch/losses.py`, fully implemented and tested with a tiny
worked numeric example.

```
git commit -m "Day 7: MSE and cross-entropy loss functions"
```

### 2. Lesson

**📘 Lesson (read this first):**
Once a network produces an output (Day 6's job), you need a single number
saying "how wrong was that" — this is the **loss**. Different kinds of
tasks call for different loss functions.

**Mean Squared Error (MSE)** is used for *regression* — predicting a
continuous number (like a price or a temperature). It's the average squared
difference between prediction and truth: `MSE = mean((y_pred - y_true)²)`.
Squaring does two useful things: it makes every error positive (so errors
in either direction count the same), and it punishes large errors
disproportionately more than small ones.

**Cross-entropy loss** is used for *classification* — predicting which
category something belongs to (our case: which of 3 Pong actions is
correct). It only looks at the probability the network assigned to the
*correct* class: `cross_entropy = -log(probability assigned to correct
class)`. Worked example: softmax gave `[0.66, 0.24, 0.10]` for
{stay, up, down}, and the correct action was actually "up" (one-hot label
`[0, 1, 0]`):
```
cross_entropy = -log(0.24) ≈ 1.43
```
If the network had instead been very confident and *correct* (say `[0.02,
0.96, 0.02]`), the loss would be `-log(0.96) ≈ 0.04` — tiny, because it was
right and confident. If it had been very confident and *wrong* (`[0.02,
0.02, 0.96]`, confidently predicting "down" when "up" was correct), the
loss on the correct class's assigned probability `0.02` would be `-log(0.02)
≈ 3.91` — much larger. This is the behavior named in the lesson's title:
cross-entropy punishes *confident wrongness* far more harshly than honest
uncertainty, which is exactly the behavior you want to train away.

One more piece sets up Day 10-11's backpropagation in advance: when softmax
and cross-entropy are used together (as they are in this whole course),
their combined derivative collapses into a strikingly simple formula:
`dLoss/dZ = probs - y_true_onehot` (divided by batch size `N`). You'll
*derive why* this clean cancellation happens on Day 10 — for now, just
implement it as given and use it starting Day 11.

### 3. Assignment
`nn_from_scratch/losses.py`:
```python
# TODO: mse_loss(y_pred, y_true)       -> np.mean((y_pred - y_true) ** 2)
# TODO: mse_loss_grad(y_pred, y_true)  -> 2 * (y_pred - y_true) / y_pred.shape[0]
# TODO: cross_entropy_loss(probs, y_true_onehot)
#       -> -np.mean(np.sum(y_true_onehot * np.log(probs + 1e-9), axis=1))
#       (the + 1e-9 avoids log(0), which would be -infinity)
# TODO: softmax_cross_entropy_grad(probs, y_true_onehot)
#       -> (probs - y_true_onehot) / probs.shape[0]
```

**Sanity Check:**
```python
import numpy as np
from nn_from_scratch.losses import cross_entropy_loss
probs = np.array([[0.66, 0.24, 0.10]])
y_true = np.array([[0, 1, 0]])   # correct action was "up"
loss = cross_entropy_loss(probs, y_true)
assert np.isclose(loss, -np.log(0.24), atol=1e-4)
print(f"Day 7 OK -- cross-entropy loss matches hand calculation: {loss:.4f}")
```

**🔗 Further resources (optional, pick what helps):**
- **3Blue1Brown ep. 2 — "Gradient descent, how neural networks learn"**
  (~21 min) — watch the first half, where he introduces the cost function
  as "how wrong is my network right now."
- Search **"cross entropy loss explained"** for a short visual walkthrough
  if the worked numeric example above needs reinforcing.

**✅ Concept Check:**
1. When would you use MSE instead of cross-entropy?
2. What kind of mistake does cross-entropy loss punish most heavily?
3. What is the "combined gradient shortcut" for softmax + cross-entropy
   together, and which day will you prove why it works?

<details><summary>Click to check your answers</summary>

1. For regression tasks — predicting a continuous number rather than a
   category. This course never uses MSE for Pong's action prediction
   (that's classification), but it's listed since it's the standard choice
   whenever the target is a continuous value.
2. Being *confidently wrong* — assigning a very low probability to the
   correct class produces a very large loss, since `-log()` of a tiny
   number is a large positive value.
3. `dLoss/dZ = probs - y_true_onehot` (divided by batch size). Day 10's
   chain-rule walkthrough derives exactly why the softmax derivative and
   the cross-entropy derivative cancel down to this simple subtraction.

</details>

---

## DAY 8 — Composing a Full Network + the XOR Problem

### 1. Milestone & GitHub Deliverable
`nn_from_scratch/network.py` with `NeuralNetwork.__init__` and `.forward()`
working end-to-end (no training yet). Test it on the XOR dataset.

```
git commit -m "Day 8: NeuralNetwork class chaining Dense+ReLU+softmax, forward pass only"
```

### 2. Lesson

**📘 Lesson (read this first):**
"Building a network" just means chaining the Day 5-7 pieces one after
another. The notation `layer_sizes=[5, 16, 3]` describes a network that
takes a 5-number input (our Pong state, from Day 4), transforms it into 16
numbers (a hidden layer), and transforms those 16 numbers into 3 numbers
(the output — one score per Pong action). As data, this is a sequence of
function calls: `Z1 = Dense1(X)` → `A1 = ReLU(Z1)` → `Z2 = Dense2(A1)` →
`probs = softmax(Z2)`. Mathematically this whole thing is one composed
function `probs = softmax(Dense2(ReLU(Dense1(X))))` — nothing more than
what you've already built, wired together in order.

Why bother with the hidden layer at all? Because of problems like **XOR**:
given inputs `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`, the correct outputs are `0,
1, 1, 0` — you cannot draw one straight line that separates the "0" outputs
from the "1" outputs. Recall from Day 3 that a single `Dense` layer (even
followed by an activation) can only carve up its input space with straight
lines/planes — this is a direct consequence of matrix multiplication being
a *linear* operation. A hidden layer lets the network first bend the input
space, via its own non-linear activation, into a new representation where a
straight line *can* separate the classes. This is the whole reason "deep"
learning has "depth" — every extra hidden layer buys the network another
chance to reshape the problem into something linearly separable. You'll
prove this concretely on Day 12, when your from-scratch network solves XOR
to 100% accuracy.

### 3. Assignment
- `NeuralNetwork.__init__(self, layer_sizes, output_activation="softmax")`:
  - `# TODO: build self.layers = [Dense(layer_sizes[i], layer_sizes[i+1]) for i in range(len(layer_sizes)-1)]`
  - Store `output_activation` for use in `forward()`.
- `NeuralNetwork.forward(self, X)`:
  - `# TODO: pass X through each Dense layer`
  - `# TODO: apply relu() after every layer EXCEPT the last`
  - `# TODO: apply softmax() (or sigmoid, or nothing) after the LAST layer,`
  - `#        depending on self.output_activation`
  - `# TODO: return the final output`
- Leave `backward`, `train_step`, `predict` as `pass` for now (Days 11-12).

**Sanity Check:**
```python
import numpy as np
from nn_from_scratch.network import NeuralNetwork
net = NeuralNetwork(layer_sizes=[2, 4, 2], output_activation="softmax")
X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)  # XOR inputs
out = net.forward(X)
assert out.shape == (4, 2)
assert np.allclose(out.sum(axis=1), 1.0), "softmax rows must sum to 1"
print("Day 8 OK -- forward pass through full network works:", out)
```

**🔗 Further resources (optional, pick what helps):**
- **3Blue1Brown ep. 1 (re-watch 10:00–19:00)** — the part showing multiple
  layers stacked as function composition.
- Search **"XOR not linearly separable"** for a diagram — seeing the four
  points plotted with no possible dividing line makes the Day 2-lesson
  intuition click fastest.

**✅ Concept Check:**
1. Why can't a single Dense layer (no hidden layer) ever solve XOR?
2. In plain English, what is a "forward pass"?
3. For `layer_sizes=[5, 16, 3]`, how many `Dense` layers exist in total?

<details><summary>Click to check your answers</summary>

1. XOR's two classes aren't linearly separable — no single straight
   line/plane can divide them, and a single layer (being a linear
   operation) can only draw straight decision boundaries.
2. Running an input through every layer, in order, to produce the
   network's output/prediction — no training happens during a forward
   pass, it's pure computation using the current weights.
3. Two: one `Dense(5, 16)` and one `Dense(16, 3)`. The number of entries in
   `layer_sizes` minus one equals the number of `Dense` layers.

</details>

---

## DAY 9 — Calculus Refresher: Derivatives, Partial Derivatives & Gradients

### 1. Milestone & GitHub Deliverable
`training/calculus_warmup.py`, implementing and testing a numerical
derivative function against known formulas.

```
git commit -m "Day 9: calculus refresher — derivatives, partial derivatives, gradients"
```

### 2. Lesson

**📘 Lesson (read this first):**
A **derivative** answers one question: "if I nudge the input a tiny bit,
how much does the output change, and in which direction?" It's the *slope*
of a function at one specific point.

For `f(x) = x²`, the derivative is `f'(x) = 2x` (a general rule called the
**power rule**: the derivative of `x^n` is `n·x^(n-1)`). At `x=3`:
`f'(3) = 6` — meaning near `x=3`, nudging `x` up by a tiny amount increases
`f(x)` by roughly 6 times as much. Try a second example to see the pattern:
`f(x) = 3x² + 2x` has derivative `f'(x) = 6x + 2` (apply the power rule to
each term separately — this is allowed because derivatives of sums are sums
of derivatives). At `x=1`: `f'(1) = 8`.

You don't need to memorize calculus rules to *use* derivatives in this
course, though — you can always **estimate** one numerically, without
knowing any formula, by nudging `x` a tiny amount `ε` (epsilon) in both
directions and seeing how much `f(x)` changed:
```
f'(x) ≈ [f(x+ε) - f(x-ε)] / (2ε)
```
Try it for `f(x)=x²` at `x=3`, `ε=0.001`:
`f(3.001)=9.006001`, `f(2.999)=8.994001`,
`(9.006001 - 8.994001) / 0.002 = 6.0` — matches `f'(3)=6` from the formula.
**This is exactly the gradient-checking trick you'll use on Day 12** — now
you've seen why it works, on the simplest possible example, before applying
it to a whole neural network.

A **partial derivative** (`∂`, from `GLOSSARY.md`) extends this idea to
functions of *several* variables — "how much does the output change if I
nudge just THIS ONE input, holding every other input fixed?" For `f(x, y) =
x²·y`, the partial derivative with respect to `x` (written `∂f/∂x`) treats
`y` as a constant and differentiates as normal: `∂f/∂x = 2x·y`. The partial
derivative with respect to `y` treats `x` as a constant: `∂f/∂y = x²`. At
`(x,y) = (2, 3)`: `∂f/∂x = 2(2)(3) = 12` and `∂f/∂y = 2² = 4`.

A **gradient** (`∇`) is simply the *vector* containing every partial
derivative at once: `∇f = [∂f/∂x, ∂f/∂y] = [12, 4]` at the point `(2, 3)` in
the example above. The gradient always points in the direction that makes
the function increase *fastest* from that point. This is the single most
important fact in all of deep learning: since we want to *decrease* loss,
**gradient descent** always takes a step in the *opposite* direction of the
gradient — `parameter -= lr * gradient` — which you previewed conceptually
on Day 5 and will implement for real on Day 11. A loss function with
thousands of weights has a gradient with thousands of entries — one partial
derivative per weight — but it's the exact same idea as the 2-variable
example above, just bigger.

### 3. Assignment
`training/calculus_warmup.py`:
```python
# TODO 1: implement numerical_derivative(f, x, eps=1e-5):
#         return (f(x + eps) - f(x - eps)) / (2 * eps)
# TODO 2: test it against f = lambda x: x**2 at x=3.0 -- should print ~6.0
# TODO 3: test it against f = lambda x: 3*x**2 + 2*x at x=1.0 -- should
#         print ~8.0 (compare against the hand-derived formula 6x+2)
# TODO 4: implement numerical_partial_derivative(f, point, index, eps=1e-5)
#         where `point` is a list like [2.0, 3.0] and `index` says which
#         entry to nudge (0 for x, 1 for y). Hint: copy the point, nudge
#         ONLY point[index] by +eps and -eps, call f(*nudged_point) both
#         times, and apply the same formula as TODO 1.
# TODO 5: test it against f = lambda x, y: x**2 * y at point [2.0, 3.0]:
#         index=0 should give ~12.0, index=1 should give ~4.0
```

**Sanity Check:**
```python
import math
assert math.isclose(numerical_derivative(lambda x: x**2, 3.0), 6.0, abs_tol=1e-3)
assert math.isclose(numerical_partial_derivative(lambda x, y: x**2 * y, [2.0, 3.0], 0), 12.0, abs_tol=1e-3)
assert math.isclose(numerical_partial_derivative(lambda x, y: x**2 * y, [2.0, 3.0], 1), 4.0, abs_tol=1e-3)
print("Day 9 OK -- numerical derivatives and partial derivatives match hand-worked formulas.")
```

**🔗 Further resources (optional, pick what helps):**
- **3Blue1Brown — "Essence of Calculus," Chapter 1-2** — the visual framing
  of a derivative as "the slope of the tangent line" is the best available
  intuition builder, and directly sets up Chapter 3-4 (chain rule) that
  you'll watch on Day 10.
- **Khan Academy — "Derivatives introduction"** — if you want worked
  practice problems with the power rule beyond the two examples above.

**✅ Concept Check:**
1. In plain English, what does a derivative measure?
2. Why can you estimate a derivative numerically without knowing any
   calculus formula at all?
3. What's the difference between a partial derivative and a full
   gradient?

<details><summary>Click to check your answers</summary>

1. How much a function's output changes when you nudge its input a tiny
   amount — the slope of the function at that specific point.
2. Because the definition of a derivative is a limit of "how much did the
   output change divided by how much the input changed" — you can
   approximate that directly by nudging the input a tiny amount in code and
   measuring the actual output change, no formula required.
3. A partial derivative is one single entry — "how much does output change
   if I nudge just THIS ONE input." A gradient is the full vector
   containing every partial derivative at once, one per input variable.

</details>

---

## DAY 10 — The Chain Rule, Step by Step (Pen & Paper → Code)

### 1. Milestone & GitHub Deliverable
`training/chain_rule_practice.py`, computing nested-function derivatives
both by hand (via the chain rule) and numerically (via Day 9's
`numerical_derivative`), confirming they agree.

```
git commit -m "Day 10: chain rule practice — the derivation backprop is built on"
```

### 2. Lesson

**📘 Lesson (read this first):**
The **chain rule** lets you find the derivative of a function built out of
smaller functions nested inside each other — exactly the situation you're
in with a multi-layer network (Day 8). If `y = f(g(x))`, then:
```
dy/dx = f'(g(x)) × g'(x)
```
"Multiply the slopes along the way." Worked example: let `g(x) = 2x + 1`
and `f(u) = u²`, so `y = (2x+1)²`. Then `g'(x) = 2` and `f'(u) = 2u`, so
`dy/dx = f'(g(x)) × g'(x) = 2(2x+1) × 2 = 4(2x+1)`. At `x=1`: `g(1) = 3`,
`y = 3² = 9`, and `dy/dx = 4(3) = 12`. Verify this numerically yourself in
today's assignment using Day 9's tool, and you'll see both methods agree.

Now extend to a **3-function chain**: `y = f(g(h(x)))`. The chain rule
simply multiplies three slopes instead of two: `dy/dx = f'(g(h(x))) ×
g'(h(x)) × h'(x)`. This is exactly the shape of a neural network's forward
pass — `loss = CrossEntropy(Softmax(Dense2(ReLU(Dense1(X)))))` is a chain of
*five* nested functions, and backpropagation is nothing more than applying
this same "multiply the slopes along the chain" rule five times, once per
function, walking backward.

**Deriving the softmax + cross-entropy shortcut from Day 7.** Here's the
payoff of today's lesson: you can now see *why* `dLoss/dZ2 = probs -
y_true_onehot` is true, instead of just trusting it. Picture the chain:
`loss` depends on `probs`, and `probs` depends on `Z2` (softmax's input).
By the chain rule, `dLoss/dZ2 = (dLoss/dprobs) × (dprobs/dZ2)`. Both of
those individual derivatives are individually messy (softmax's derivative
involves every output affecting every other output; cross-entropy's
derivative involves a division). But when you multiply them together and
simplify algebraically, almost everything cancels, leaving the strikingly
clean result `probs - y_true_onehot`. This is a famous, deliberately
convenient pairing — softmax and cross-entropy are so often used together
*because* their combined gradient is this simple — and it's why Day 7 asked
you to implement that formula directly rather than computing each piece
separately.

**Pushing gradient backward through a Dense layer.** The same logic answers
the question Day 11 needs: given `dLoss/dZ` (the gradient flowing *into* a
Dense layer from the layer after it), how do you find `dLoss/dW`, `dLoss/db`,
and the gradient to pass to the *previous* layer? Recall `Z = A_prev @ W +
b` from Day 5. Each entry of `Z` is built from a dot product — a sum of
products — and the chain rule applied to a sum of products (a short,
believable leap from the single-variable examples above, formalized by
matrix calculus which we won't derive line-by-line here) gives three clean
results, all built from ordinary matrix multiplication:
```
dW       = A_prev.T @ dZ        (shape matches W: input_dim × output_dim)
db       = dZ.sum(axis=0)       (shape matches b: output_dim,)
dA_prev  = dZ @ W.T             (gradient to hand to the PREVIOUS layer)
```
Every one of these three lines is something you already know how to
compute from Days 2-3 (transpose, matrix multiply, `sum(axis=0)`) — today's
lesson is understanding *why* these specific operations are the correct
ones, so Day 11's code isn't just typed from a template, but something you
could have derived yourself.

### 3. Assignment
`training/chain_rule_practice.py`:
```python
import math
from training.calculus_warmup import numerical_derivative  # reuse Day 9's tool

# TODO 1: by hand (on paper or in a comment), derive dy/dx for y=(2x+1)^2
#         using the chain rule, following the worked example in the lesson.
#         Write a function `analytical_derivative_1(x)` implementing your
#         hand-derived formula (4*(2x+1)).
# TODO 2: write `f1(x) = (2*x + 1)**2` and verify
#         numerical_derivative(f1, x) matches analytical_derivative_1(x)
#         for a few different values of x (e.g. x = 0, 1, 2, -1).
# TODO 3: do the same for a 3-function chain of your choosing, e.g.
#         y = sigmoid(3x + 1)**2 -- derive the analytical derivative by
#         hand using the chain rule (you'll need sigmoid_grad from Day 6),
#         then verify it against numerical_derivative at a few x values.
# TODO 4: in a comment, write out in your own words why dLoss/dZ2 for
#         softmax+cross-entropy simplifies to `probs - y_true_onehot` --
#         you don't need the full algebraic derivation, just restate the
#         lesson's explanation in your own sentence to confirm it clicked.
```

**Sanity Check:**
```python
for x in [0.0, 1.0, 2.0, -1.0]:
    assert math.isclose(numerical_derivative(f1, x), analytical_derivative_1(x), rel_tol=1e-3)
print("Day 10 OK -- hand-derived chain-rule derivatives match numerical checks.")
print("You're now ready to implement real backpropagation on Day 11.")
```

**🔗 Further resources (optional, pick what helps):**
- **3Blue1Brown — "Essence of Calculus," Chapter 4 (Chain rule) + "What is
  backpropagation really doing?" + "Backpropagation calculus"** (Neural
  Networks ep. 3-4, ~24 min combined) — watch all three now; this is the
  single most important viewing block in the whole course, and you're now
  fully primed for it after today's worked examples.
- **Andrej Karpathy — "The spelled-out intro to neural networks and
  backpropagation: building micrograd"** (first ~40 minutes) — watching him
  build backprop from scalars up makes the matrix version in Day 11 click
  even faster.

**✅ Concept Check:**
1. For `y = f(g(x))`, what does the chain rule say `dy/dx` equals?
2. Why do softmax and cross-entropy's combined gradient simplify to the
   clean formula `probs - y_true_onehot`, instead of staying messy?
3. What three quantities does a Dense layer's backward pass need to
   compute, and which matrix operations (from Days 2-3) compute each one?

<details><summary>Click to check your answers</summary>

1. `dy/dx = f'(g(x)) × g'(x)` — multiply the "local" derivative of the
   outer function (evaluated at the inner function's output) by the
   derivative of the inner function.
2. Individually, softmax's derivative and cross-entropy's derivative are
   both messy, but softmax and cross-entropy are deliberately paired
   together specifically because multiplying their derivatives together
   (as the chain rule requires) causes almost everything to cancel
   algebraically, leaving the simple subtraction.
3. `dW = A_prev.T @ dZ` (transpose + matmul), `db = dZ.sum(axis=0)` (axis
   sum), and `dA_prev = dZ @ W.T` (matmul + transpose) — all three built
   from the exact NumPy/linear-algebra operations practiced on Days 2-3.

</details>

---

## DAY 11 — Backpropagation Implementation

### 1. Milestone & GitHub Deliverable
`Dense.backward()` fully implemented, plus `NeuralNetwork.backward()` and
`train_step()`. This is the day everything from Days 9-10 gets put to work.

```
git commit -m "Day 11: backward pass + chain-rule backprop through Dense layers"
```

### 2. Lesson

**📘 Lesson (read this first):**
Recall the three formulas you derived (and verified numerically) on Day 10:
given the gradient flowing *into* a Dense layer, `grad_output` (what Day 10
called `dZ`), the layer's backward pass computes:
```
dW         = self.input.T @ grad_output     # shape matches W
db         = grad_output.sum(axis=0)        # shape matches b
grad_input = grad_output @ self.W.T         # handed to the PREVIOUS layer
```
`self.input` here is exactly what you cached in `Dense.forward` on Day 5 —
today is the payoff of that caching. `dW` and `db` are what gradient
descent will use to update this layer's weights; `grad_input` is what gets
passed backward to whichever layer comes before this one, continuing the
chain.

For the *whole* network (Day 8's `NeuralNetwork`), backpropagation walks
through this exact same 3-line pattern once per layer, in **reverse order**
from how the forward pass ran. Start with the easy part: recall from Day 7
and Day 10 that for softmax + cross-entropy together, the gradient flowing
out of the final layer is simply `probs - y_true_onehot` (divided by batch
size) — no per-layer backward pass needed for that step, it's already the
combined shortcut. From there, walking backward through each earlier
layer:
1. If this isn't the very last layer, first multiply the incoming gradient
   by `relu_grad(Z)` (using that layer's *cached* pre-activation `Z` from
   Day 5) — this "undoes" the ReLU from the forward pass, recalling Day 6's
   definition that ReLU's derivative is `1` where `Z>0` and `0` elsewhere,
   exactly zeroing out gradient flow through neurons that were "off."
2. Call that layer's `.backward(grad)`, which computes `dW`/`db` internally
   and returns `grad_input` — the gradient to hand to the *next* layer
   back (i.e. the previous layer in the forward pass).
3. Repeat for every layer, walking from the output back to the input.

Once every layer has its `dW` and `db` computed, **gradient descent** itself
(Day 9's core idea) is a one-line update per layer: `self.W -= lr * self.dW`
and `self.b -= lr * self.db` — step a little bit *against* the gradient,
exactly as derived on Day 9, because the gradient points toward increasing
loss.

### 3. Assignment
- `Dense.backward(self, grad_output)`:
  - `# TODO: self.dW = self.input.T @ grad_output`
  - `# TODO: self.db = grad_output.sum(axis=0)`
  - `# TODO: grad_input = grad_output @ self.W.T`
  - `# TODO: return grad_input`
  - Also add `Dense.update(self, lr)`: `self.W -= lr * self.dW; self.b -=
    lr * self.db`.
- `NeuralNetwork.backward(self, X, y_true_onehot)`:
  - `# TODO: probs = self.forward(X)` (this also (re-)fills every layer's cache)
  - `# TODO: loss = cross_entropy_loss(probs, y_true_onehot)`
  - `# TODO: grad = softmax_cross_entropy_grad(probs, y_true_onehot)`
  - `# TODO: loop through self.layers in REVERSE order:`
  - `#         if not the LAST layer in this reversed loop (i.e. not the`
  - `#         output layer), first do grad = grad * relu_grad(layer's cached Z)`
  - `#         grad = layer.backward(grad)`
  - `# TODO: return loss`
- `NeuralNetwork.train_step(self, X, y_true_onehot, lr)`:
  - `# TODO: loss = self.backward(X, y_true_onehot)`
  - `# TODO: for layer in self.layers: layer.update(lr)`
  - `# TODO: return loss`

**Sanity Check:**
```python
import numpy as np
from nn_from_scratch.network import NeuralNetwork
net = NeuralNetwork(layer_sizes=[2, 8, 2], output_activation="softmax")
X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y = np.array([[1,0],[0,1],[0,1],[1,0]], dtype=float)  # XOR one-hot labels
loss_before = net.train_step(X, y, lr=0.5)
loss_after = net.train_step(X, y, lr=0.5)
assert loss_after < loss_before, "loss should decrease after a training step"
print(f"Day 11 OK -- loss went from {loss_before:.4f} to {loss_after:.4f}")
```

**🔗 Further resources (optional, pick what helps):**
- If Day 10's videos left anything fuzzy, this is the natural day to
  re-watch **3Blue1Brown ep. 3-4** with your own code open side by side —
  pause at each equation and find the matching line in your `backward()`.
- **CS231n notes, "Backpropagation"** (cs231n.github.io/optimization-2/) for
  a text-based walkthrough covering the same ground as the videos.

**✅ Concept Check:**
1. What does `grad_output` passed into `Dense.backward` actually
   represent?
2. Why multiply by `relu_grad(Z)` when backpropagating gradient through a
   ReLU activation, but NOT after the final softmax+cross-entropy layer?
3. What two quantities must `Dense.backward` compute to make gradient
   descent possible, besides `grad_input`?

<details><summary>Click to check your answers</summary>

1. The gradient of the loss with respect to this layer's *output*
   (`dLoss/dZ`) — handed down from whatever comes after it in the forward
   pass.
2. ReLU's derivative zeroes out gradient flow through neurons that were
   "off" (`Z≤0`) during the forward pass. The final layer doesn't need this
   step separately because the softmax+cross-entropy combined shortcut
   (`probs - y_true_onehot`, derived Day 10) already IS the correct
   gradient flowing out of that layer — there's no separate activation
   gradient to multiply in.
3. `dW` (`= self.input.T @ grad_output`) and `db`
   (`= grad_output.sum(axis=0)`) — the numbers `layer.update(lr)` uses to
   nudge the weights and bias.

</details>

---

## DAY 12 — Gradient Checking & XOR to Convergence

### 1. Milestone & GitHub Deliverable
`nn_from_scratch/grad_check.py`, `training/xor_test.py` (trains XOR to
~100% accuracy), `utils/plotting.py` with a saved loss-curve PNG.

```
git commit -m "Day 12: numerical gradient checking + XOR converges + loss curve plot"
```

### 2. Lesson

**📘 Lesson (read this first):**
You hand-derived backprop over Days 10-11, which means it's entirely
possible you made a sign error or transposed a matrix wrong — it would
still "run" without crashing, just learn badly or not at all. **Gradient
checking** catches this with near-certainty, and it's literally Day 9's
`numerical_derivative` tool applied to a real network instead of a toy
function: for one specific weight inside `net.layers[0].W`, nudge it by
`+ε`, compute the loss via `net.backward(X, y)`, call that `loss_plus`;
nudge it by `-ε` instead and get `loss_minus`; estimate the gradient as
`(loss_plus - loss_minus) / (2ε)`. Critically, this estimate never touches
your `backward()` code at all — it only uses `forward()`/`backward()` to
*read off the loss*, so it's a fully independent source of truth. Compare
this numerical estimate against the analytic gradient your `backward()`
actually computed (`net.layers[0].dW`); if they agree to roughly 4 decimal
places (relative error `< 1e-4`), your hand-written chain rule is
mathematically correct. This technique is slow (one extra pair of forward
passes *per parameter*), so — exactly as noted for the toy version on Day
9 — it's only ever used to *verify* code once, never during actual
training.

Today you'll also finally watch your from-scratch network solve a
genuinely non-linear problem end to end: train the Day 8 `NeuralNetwork` on
the 4-row XOR dataset using the `train_step` you wrote on Day 11, for a few
thousand iterations, and confirm predictions reach 100% accuracy — directly
proving the Day 8 lesson's claim that a hidden layer makes XOR solvable.
You'll also get your first look at **matplotlib**, a plotting library:
`plt.plot(losses)` draws a line chart from a list of numbers, and
`plt.savefig(path)` writes it to a file instead of (or in addition to)
showing it on screen — this is how you'll visualize every loss/win-rate
curve for the rest of the course, and eventually embed these charts in your
`README.md` as portfolio evidence.

### 3. Assignment
- `grad_check.py`:
  - `numerical_gradient(network, X, y_true, param_array, epsilon=1e-5)`:
    for each index `i` in `param_array` (flatten it first): bump
    `param_array.flat[i] += epsilon`, compute loss via `network.backward(X,
    y_true)`, call it `loss_plus`; bump `-2*epsilon` to get `loss_minus`;
    estimate gradient as `(loss_plus - loss_minus) / (2*epsilon)`; restore
    the original value before moving to the next index.
  - `relative_error(analytic, numeric)`:
    `np.abs(analytic - numeric) / (np.abs(analytic) + np.abs(numeric) + 1e-8)`,
    return `.max()`.
  - Run this check against `net.layers[0].dW` specifically — one small
    weight matrix is proof enough.
- `training/xor_test.py`: train the `NeuralNetwork` on the 4-row XOR
  dataset for ~2000 iterations at `lr=0.5`, storing the loss every
  iteration in a list; implement `predict()` now too:
  `np.argmax(self.forward(X), axis=1)`. Call
  `plot_loss_curve(losses, "checkpoints/xor_loss.png")` at the end.
- `utils/plotting.py`: `plt.plot(losses); plt.title(title); plt.xlabel("iteration");
  plt.ylabel("loss"); plt.savefig(save_path)`.

**Sanity Check:**
```python
# inside xor_test.py, after training:
preds = net.predict(X)
assert (preds == np.argmax(y, axis=1)).all(), "XOR must be solved 100% after training"

# inside a grad-check script:
error = relative_error(analytic_grad, numeric_grad)
assert error < 1e-4, f"gradient check failed, relative error={error}"
print("Day 12 OK -- XOR solved AND backprop verified via gradient checking.")
```

**🔗 Further resources (optional, pick what helps):**
- **CS231n notes, "Gradient checks"** (cs231n.github.io/neural-networks-3/#gradcheck).
- **Matplotlib official "Pyplot tutorial"** — just enough to recognize
  `plot`, `title`, `xlabel`/`ylabel`, and `savefig`.

**✅ Concept Check:**
1. Why is gradient checking only ever used to *verify* code, never during
   real training?
2. Roughly what relative error between the analytic and numeric gradient
   indicates your backprop is correct?
3. What does "XOR solved to 100% accuracy" actually prove about your
   NumPy network, tying back to Day 8's lesson?

<details><summary>Click to check your answers</summary>

1. It's extremely slow — it needs two extra forward passes for *every
   single parameter* in the network, which is fine once as a correctness
   check but far too slow to use every training step.
2. Roughly `< 1e-4`. Much larger than that usually means a bug in
   `backward()` (a sign error, wrong transpose, etc.).
3. It proves Day 8's claim concretely: a hidden layer lets the network bend
   its input space into something linearly separable, letting it solve a
   problem that no single Dense layer could ever solve — your hand-written
   forward pass, backward pass, and `train_step` pipeline genuinely learned
   a non-linear pattern, not just a memorized shortcut.

</details>

---

## DAY 13 — Imitation Learning Theory & Data Logging

### 1. Milestone & GitHub Deliverable
`training/log_data.py`, run it to produce `data/logged_games.npz`
containing thousands of `(state, action)` pairs recorded from the built-in
bot. A short pandas exploration of the dataset's class balance.

```
git commit -m "Day 13: data logging pipeline for behavior-cloning dataset"
```

### 2. Lesson

**📘 Lesson (read this first):**
Recall from Day 1 that this course's Phase 1 trains under *supervised*
learning before Phase 2 switches to reinforcement learning. Today is where
that choice becomes concrete. Before tackling the much harder trial-and-
error RL math (Day 19+), you'll first teach your Day 8-11 NumPy network to
**copy** the rule-based bot from Day 4's `PongEnv`. This is called
**behavior cloning** (a form of imitation learning): treat it as an
ordinary supervised classification problem — input = Pong state (the
5-number vector from Day 4), label = the action the bot took (0, 1, or 2).
It's the exact same math you just proved works on XOR (Day 12), just with
Pong-shaped data instead of toy data. This gets you a working, *decent*
agent fast, using 100% supervised learning you already understand, before
Phase 2 asks you to learn from reward signal alone.

Keep this limitation in mind going in, since it directly motivates Phase 2:
a cloned policy's skill ceiling is the teacher's skill ceiling — it can get
*close* to the bot, never meaningfully exceed it, because every label it
trained on came from the bot's own behavior. Reinforcement learning (Day
19 onward) removes this ceiling entirely by learning from actual
win/loss outcomes instead of a fixed teacher's example moves.

### 3. Assignment
- `training/log_data.py`:
  ```python
  def collect_episodes(env, policy_fn, num_episodes):
      # policy_fn(state) -> action, letting you plug in any decision rule
      # TODO: reset env, loop step()-ing with policy_fn(current_state),
      # append (state, action) every single frame (not just at episode end),
      # continue across many episodes until you have thousands of rows.
      # Return states: np.ndarray (N,5), actions: np.ndarray (N,)
  ```
- Since the bot's decision logic lives inside `PongEnv`'s private
  `_opponent_action`, write your OWN standalone `bot_policy(state)`
  function in `log_data.py` that mimics it using only the 5-feature state
  (comparing ball_y to paddle_y, recalling Day 4's state vector) — good
  practice re-deriving a policy purely from the state a real sensor-based
  agent would have access to.
- Collect ~300 episodes with `render=False`, save via
  `np.savez("data/logged_games.npz", states=states, actions=actions)`.
- Use pandas to sanity-check class balance:
  `pd.Series(actions).value_counts(normalize=True)` — if one action
  dominates 90%+, your bot policy's dead zone (recall Day 4's
  `bot_difficulty` concept) is too lazy; tune the threshold.

**Sanity Check:**
```python
import numpy as np
data = np.load("data/logged_games.npz")
states, actions = data["states"], data["actions"]
assert states.shape[1] == 5
assert set(np.unique(actions)).issubset({0,1,2})
assert len(states) > 2000, "collect more episodes for a useful dataset"
print(f"Day 13 OK -- {len(states)} (state, action) pairs logged.")
```

**🔗 Further resources (optional, pick what helps):**
- Search **"behavior cloning imitation learning introduction"** for a
  short explainer (15-20 min read) covering the core idea and its
  limitations.

**✅ Concept Check:**
1. What's the fundamental skill ceiling of behavior cloning?
2. Why log a `(state, action)` pair on *every single frame*, rather than
   just once per episode?
3. Why check the class balance of logged actions with pandas before
   training?

<details><summary>Click to check your answers</summary>

1. It can only approach the skill of the teacher it was copying — it has
   no mechanism to learn anything the teacher didn't already demonstrate.
2. Behavior cloning is supervised learning over *individual decisions*, not
   over whole-episode outcomes — each frame is one labeled training
   example.
3. If one action dominates the dataset (e.g. "stay" is 90% of labels), the
   network can get deceptively high accuracy by nearly always predicting
   that one action, without actually learning to track the ball.

</details>

---

## DAY 14 — Mini-Batches, Epochs, Train/Test Split & Overfitting

### 1. Milestone & GitHub Deliverable
`training/data_utils.py`: a reusable `train_test_split` and mini-batch
generator you'll plug into both the NumPy training loop (Day 15) and the
PyTorch one (Day 18).

```
git commit -m "Day 14: data_utils — train/test split + mini-batch generator"
```

### 2. Lesson

**📘 Lesson (read this first):**
Your Day 13 dataset has thousands of rows — far too many to feed through
`train_step` all at once every iteration (slow, and the gradient becomes
an average over the *entire* dataset at once, which can make training
sluggish and prone to getting stuck). The standard fix is **mini-batch
gradient descent**: shuffle your data, then feed it through in small
chunks (e.g. 64 rows at a time), calling `train_step` once per chunk. Each
mini-batch gives a slightly *noisy* but *cheap* estimate of the "true"
gradient over the whole dataset — and that noise actually helps training
escape small, unhelpful dips in the loss surface rather than getting stuck
in them. One full pass through every mini-batch in your dataset is called
an **epoch**; you'll typically train for many epochs (e.g. 30), re-shuffling
the data each time so the mini-batches are a different mix every epoch.

Just as important is the **train/test split**. You must hold out a slice
of your data (commonly 20%) that the network *never* trains on at all. Here
is the concept this whole day is really about: **overfitting**. Imagine a
student who memorizes the exact answers to last year's practice exam
questions, word for word, without understanding the underlying material —
they'll ace that exact practice exam, but fail a real exam with new
questions. A network can do the same thing: given enough capacity and
training time, it can memorize quirks specific to your exact training
examples rather than learning the general pattern ("ball above paddle →
move up") that would work on *new* situations it hasn't seen. The tell-tale
sign is a gap between train accuracy and test accuracy: if accuracy on data
the network HAS trained on is high, but accuracy on data it has NEVER seen
(the held-out test set) is much lower, it has memorized rather than
learned. The opposite failure, **underfitting**, is when the network is too
simple or undertrained to capture even the patterns in the training data —
low accuracy on both train and test. You'll watch for this overfitting gap
starting Day 15, and it will matter again when you fine-tune on a human's
specific playstyle in Phase 2 (where a similar failure is called
*catastrophic forgetting* — different name, related root cause of fitting
too narrowly to a small slice of data).

(Two terms worth knowing exist, even though this course doesn't implement
them: a third split called a **validation set** is sometimes held out
*during* training to tune hyperparameters without ever touching the final
test set, and **regularization** techniques like dropout or L2 weight
penalties deliberately make a network slightly "dumber" during training
specifically to discourage memorization. Both are standard next steps
beyond this course if you want to go deeper later.)

### 3. Assignment
`training/data_utils.py`:
```python
import numpy as np

def train_test_split(X, y, test_size=0.2, seed=None):
    # TODO: if seed is not None, np.random.seed(seed)
    # TODO: n = len(X); create a shuffled array of indices 0..n-1
    #       (np.random.permutation(n))
    # TODO: compute how many examples go in the test set (int(n * test_size))
    # TODO: split the shuffled indices into test_idx and train_idx
    # TODO: return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def iterate_minibatches(X, y, batch_size=64, shuffle=True):
    # TODO: n = len(X); build an array of indices 0..n-1
    # TODO: if shuffle: np.random.shuffle(indices) (in place, no return value)
    # TODO: loop over indices in steps of batch_size, yielding
    #       (X[batch_idx], y[batch_idx]) for each chunk -- this makes the
    #       function a GENERATOR (use `yield`, not `return`), so a caller
    #       can write `for X_batch, y_batch in iterate_minibatches(...):`
```

**Sanity Check:**
```python
import numpy as np
from training.data_utils import train_test_split, iterate_minibatches

X, y = np.random.randn(1000, 5), np.random.randint(0, 3, size=1000)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=0)
assert len(X_train) == 800 and len(X_test) == 200
assert len(X_train) + len(X_test) == len(X)

batches = list(iterate_minibatches(X_train, y_train, batch_size=64))
total_rows = sum(len(xb) for xb, yb in batches)
assert total_rows == len(X_train), "every row should appear in exactly one batch per epoch"
print(f"Day 14 OK -- split into {len(X_train)} train / {len(X_test)} test, "
      f"{len(batches)} mini-batches per epoch.")
```

**🔗 Further resources (optional, pick what helps):**
- **CS231n notes, "Mini-batch Gradient Descent"** (cs231n.github.io/optimization-1/).
- Search **"overfitting vs underfitting"** for one of the many diagram-based
  explainers showing the classic train-vs-test learning curves — seeing the
  two curves diverge visually cements the idea fast.

**✅ Concept Check:**
1. What's the risk of training without ever holding out a test set?
2. What's the difference between overfitting and underfitting?
3. Why use a generator (`yield`) for `iterate_minibatches` instead of
   building and returning one big list of all batches at once?

<details><summary>Click to check your answers</summary>

1. You can't tell whether the network is actually learning general patterns
   or just memorizing the training data — test accuracy is the only honest
   signal of that.
2. Overfitting: the model memorizes training-set quirks and performs much
   worse on new/unseen data (high train accuracy, low test accuracy).
   Underfitting: the model is too simple or undertrained to capture even
   the training data's patterns (low accuracy everywhere).
3. A generator produces one batch at a time on demand rather than building
   every batch in memory upfront — more memory-efficient, and it's the
   standard Python pattern for this kind of "give me the next chunk"
   workflow.

</details>

---

## DAY 15 — Train the NumPy Network on Real Pong Data

### 1. Milestone & GitHub Deliverable
`training/train_numpy_nn.py`: full mini-batch training loop using Day 11's
`NeuralNetwork` on the Day 13 dataset, via Day 14's `data_utils`, plus a
saved loss curve and a held-out test accuracy number.

```
git commit -m "Day 15: NumPy NN trained on logged Pong data (behavior cloning v1)"
```

### 2. Lesson

**📘 Lesson (read this first):**
Today has almost no new theory — it's the payoff of Days 8-14, all wired
together for the first time on real data instead of toy examples. One
small new piece: your actions are integers `{0,1,2}`, but `cross_entropy_loss`
(Day 7) expects one-hot vectors like `[1,0,0]`. Recall Day 3's identity
matrix (`np.eye(3)`) — `np.eye(3)[actions]` does one-hot encoding in a
single line, by using each integer as a *row index* into the identity
matrix: `np.eye(3)[1]` picks out row 1, which is `[0,1,0]`, exactly the
one-hot encoding of the integer `1`.

### 3. Assignment
- Load `data/logged_games.npz`, then use Day 14's `train_test_split` to get
  an 80/20 train/test split.
- One-hot encode actions for BOTH splits: `y_onehot = np.eye(3)[actions]`.
- Build `net = NeuralNetwork(layer_sizes=[5, 32, 3])` (5 input features →
  32 hidden → 3 actions).
- Training loop using Day 14's `iterate_minibatches`:
  ```python
  # TODO: for each epoch (try ~30):
  #   epoch_losses = []
  #   for X_batch, y_batch in iterate_minibatches(X_train, y_train_onehot, batch_size=64):
  #       loss = net.train_step(X_batch, y_batch, lr=0.05)
  #       epoch_losses.append(loss)
  #   record mean(epoch_losses) for this epoch into a list for plotting
  # TODO: after training, compute accuracy on the held-out test set:
  #   preds = net.predict(X_test); accuracy = (preds == actions_test).mean()
  ```
- Plot the per-epoch loss curve with Day 12's `plot_loss_curve`.
- Record the test accuracy and loss-plot path into `README.md`'s progress
  log.

**Sanity Check:**
```python
print(f"Test accuracy: {accuracy:.2%}")
assert accuracy > 0.70, "if accuracy is near 33% (random), check your one-hot encoding / lr"
print("Day 15 OK -- NumPy network has learned to imitate the bot from raw data.")
```

**🔗 Further resources (optional, pick what helps):**
- No new resources today — this is a good day to just run your pipeline,
  watch the loss curve, and if accuracy disappoints, revisit Day 14's
  overfitting lesson (check train vs. test accuracy separately) before
  assuming the bug is elsewhere.

**✅ Concept Check:**
1. Why convert integer actions `{0,1,2}` into one-hot vectors before
   computing `cross_entropy_loss`, and how does `np.eye(3)[actions]`
   actually do that?
2. If train accuracy is 95% but test accuracy is 60%, what does that gap
   indicate, using Day 14's vocabulary?
3. What would it mean if test accuracy came out near 33%?

<details><summary>Click to check your answers</summary>

1. `cross_entropy_loss` expects a one-hot probability distribution to
   compare against the network's output probabilities — a plain integer
   doesn't have the right shape. `np.eye(3)[actions]` uses each integer as
   a row index into the 3×3 identity matrix, picking out the correct
   one-hot row for each action.
2. Overfitting — the network has memorized specifics of the training data
   rather than learning the general ball-tracking pattern.
3. Since there are 3 possible actions, 33% is almost exactly what random
   guessing would achieve — this would indicate the network isn't learning
   anything useful at all, pointing to a bug (check one-hot encoding,
   learning rate, or whether `train_step` is actually being called).

</details>

---

## DAY 16 — Meet PyTorch: Tensors & Autograd

### 1. Milestone & GitHub Deliverable
`models/pytorch_mlp.py` — the same architecture as Day 15, rebuilt in
PyTorch, with a quick script proving its forward pass matches shape
expectations.

```
git commit -m "Day 16: rebuild the MLP in PyTorch (nn.Module + autograd)"
```

### 2. Lesson

**📘 Lesson (read this first):**
You just spent Days 9-11 hand-deriving and hand-coding the chain rule, and
Day 12 proving it correct via gradient checking. PyTorch's **autograd**
automates exactly that process. As you write ordinary-looking forward-pass
code with `torch.Tensor`s, PyTorch silently builds a computation graph
behind the scenes, recording every operation (`+`, `@`, `relu`, ...) and
*how* each output depends on its inputs — structurally the same chain of
nested functions you mapped out on Day 10. When you later call
`loss.backward()`, PyTorch walks that recorded graph backward, applying the
chain rule at every single node, functionally identical to your Day 11
`Dense.backward()`, just generalized to work for any sequence of tensor
operations, however deep. The resulting gradients get stored on each
parameter's `.grad` attribute automatically — no manual `dW`/`db`
bookkeeping required.

This is why `PongPolicyNet.forward()` looks almost suspiciously simple
compared to your NumPy `NeuralNetwork` — there's no "cache the input for
backward" logic anywhere, because tensors with `requires_grad=True` handle
that invisibly. One PyTorch convention worth internalizing now: its
`nn.CrossEntropyLoss` expects **raw logits** (pre-softmax scores), not
probabilities — it applies `log_softmax` internally in a numerically more
stable combined operation (echoing the Day 6 numerical-stability trick of
subtracting the max before exponentiating, just handled for you). This is
precisely why `forward()` returns `self.fc2(x)` directly with no softmax
call.

### 3. Assignment
`models/pytorch_mlp.py`:
```python
import torch
import torch.nn as nn

class PongPolicyNet(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=32, output_dim=3):
        super().__init__()
        # TODO: self.fc1 = nn.Linear(input_dim, hidden_dim)
        # TODO: self.relu = nn.ReLU()
        # TODO: self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # TODO: x = self.relu(self.fc1(x))
        # TODO: x = self.fc2(x)       <- raw logits, no softmax here on purpose
        # TODO: return x
```
Quick comparison script: feed the same random `(4,5)` NumPy array into both
your Day 8 `NeuralNetwork.forward` and this new `PongPolicyNet.forward`
(wrapped in `torch.tensor(..., dtype=torch.float32)`) and confirm both
output shape `(4,3)` (the actual values will differ — random weight
initialization differs between the two implementations, that's expected).

**Sanity Check:**
```python
import torch
from models.pytorch_mlp import PongPolicyNet
net = PongPolicyNet()
x = torch.randn(4, 5)
logits = net(x)
assert logits.shape == (4, 3)
assert logits.requires_grad, "logits should be part of the autograd graph"
print("Day 16 OK -- PyTorch MLP forward pass works:", logits.shape)
```

**🔗 Further resources (optional, pick what helps):**
- **PyTorch official — "Learn the Basics" tutorial**, the "Tensors,"
  "Autograd," and "Build the Neural Network" pages
  (pytorch.org/tutorials/beginner/basics/).
- Optional: revisit **Karpathy's micrograd video** around the part where
  `.backward()` auto-computes every gradient — now that you've built the
  NumPy version yourself, this "aha" moment should land immediately.

**✅ Concept Check:**
1. In one sentence, what does autograd actually do under the hood?
2. Why does `PongPolicyNet.forward` return raw logits instead of softmax
   probabilities?
3. What does `requires_grad=True` on a tensor mean?

<details><summary>Click to check your answers</summary>

1. It records every operation performed on tensors as a computation graph
   during the forward pass, then automatically applies the chain rule
   backward through that graph when `.backward()` is called.
2. `nn.CrossEntropyLoss` applies `log_softmax` internally as one combined,
   more numerically stable operation — feeding it raw logits is the
   standard, correct PyTorch convention.
3. PyTorch will track every operation applied to that tensor, building the
   computation graph needed so gradients can later be computed for it via
   `.backward()`.

</details>

---

## DAY 17 — Optimizers Deep Dive: SGD vs. Momentum vs. Adam

### 1. Milestone & GitHub Deliverable
`training/optimizer_comparison.py`: train the same small PyTorch model
twice — once with plain SGD, once with Adam — and plot both loss curves on
one chart to see the difference directly.

```
git commit -m "Day 17: optimizer comparison — SGD vs Adam convergence speed"
```

### 2. Lesson

**📘 Lesson (read this first):**
Every weight update you've done so far (Day 11's `W -= lr * dW`) is **plain
gradient descent** — step directly against the gradient, by a fixed amount
controlled by `lr`. It works, but it has two common problems in practice:
it can be painfully slow across flat regions of the loss surface (where the
gradient is small, so steps are tiny), and it can oscillate back and forth
across narrow valleys instead of heading smoothly toward the minimum.

**Momentum** fixes the oscillation/slowness problem with a simple physical
analogy: imagine a ball rolling downhill. Instead of only looking at the
*current* gradient, momentum keeps a running "velocity" that accumulates
gradients over time — if recent gradients have consistently pointed the
same direction, the ball picks up speed in that direction (like a real ball
rolling downhill gains momentum); if gradients are oscillating back and
forth, the opposing directions partially cancel out in the running
average, damping the oscillation.

**RMSProp**-style adaptive scaling solves a different problem: some
parameters might need big steps, others tiny ones, and a single global
`lr` can't serve both well. The fix: track a running average of each
parameter's *squared* recent gradients, and divide that parameter's step by
the square root of this running average. A parameter with small, consistent
gradients gets a relatively bigger effective step; a parameter with large,
noisy gradients gets a relatively smaller one, automatically, with no
manual per-parameter tuning.

**Adam** (the optimizer you've already been using in Day 15/16's PyTorch
code, now finally explained) combines both ideas: it keeps a running
average of gradients (momentum) AND a running average of squared gradients
(adaptive scaling), uses both together to compute each update, and applies
a small "bias correction" early in training to counteract both running
averages starting at zero. You don't need to memorize Adam's exact
equations — the takeaway is "gradient descent, but with per-parameter
memory of past gradients, giving each parameter its own smartly-adjusted
effective learning rate." This is why Adam is the near-universal default in
PyTorch tutorials and in this course: it converges faster and more
reliably than plain SGD on most problems, with far less manual learning
rate tuning.

### 3. Assignment
`training/optimizer_comparison.py`:
```python
# TODO: build a tiny PyTorch model (reuse PongPolicyNet, or an even
#       smaller nn.Sequential) and a toy dataset (e.g. random XOR-like data,
#       or reuse your Day 13 logged Pong data for a more realistic test)
# TODO: train it for N steps using torch.optim.SGD(model.parameters(), lr=0.1),
#       recording the loss every step into a list `sgd_losses`
# TODO: reset the model's weights (re-instantiate it) and train it AGAIN
#       for the same N steps using torch.optim.Adam(model.parameters(), lr=0.001),
#       recording into `adam_losses`
# TODO: plot both loss lists on the SAME chart (two lines, labeled "SGD"
#       and "Adam") using matplotlib directly -- plt.plot(sgd_losses,
#       label="SGD"); plt.plot(adam_losses, label="Adam"); plt.legend();
#       plt.savefig("checkpoints/optimizer_comparison.png")
```

**Sanity Check:**
```python
print(f"Final SGD loss: {sgd_losses[-1]:.4f}")
print(f"Final Adam loss: {adam_losses[-1]:.4f}")
assert sgd_losses[-1] < sgd_losses[0], "SGD loss should decrease overall"
assert adam_losses[-1] < adam_losses[0], "Adam loss should decrease overall"
print("Day 17 OK -- compare the chart: Adam typically converges faster/smoother on most problems.")
```

**🔗 Further resources (optional, pick what helps):**
- **PyTorch official — "Optimization" tutorial page**
  (pytorch.org/tutorials/beginner/basics/optimization_tutorial.html).
- Search **"momentum gradient descent visualized"** or **"Adam optimizer
  explained"** for one of the many animated visualizations comparing
  optimizer paths across a loss surface — seeing SGD zigzag versus Adam's
  smoother path is a great intuition-builder.

**✅ Concept Check:**
1. What specific problem does momentum solve that plain gradient descent
   struggles with?
2. What does the "adaptive" part of Adam/RMSProp actually adapt?
3. Why is Adam generally preferred as a default over plain SGD in this
   course and in most PyTorch tutorials?

<details><summary>Click to check your answers</summary>

1. Oscillation across narrow valleys and slow progress across flat
   regions — by accumulating a running "velocity" from recent gradients,
   consistent directions build up speed while oscillating directions
   partially cancel out.
2. The *effective learning rate per parameter* — parameters with small,
   consistent gradients get relatively bigger steps; parameters with
   large, noisy gradients get relatively smaller steps, automatically.
3. It generally converges faster and more reliably than plain SGD, with
   far less manual tuning of the learning rate needed, by combining
   momentum and per-parameter adaptive scaling.

</details>

---

## DAY 18 — Full PyTorch Training Loop + Checkpointing + Phase 1 Wrap-Up

### 1. Milestone & GitHub Deliverable
`training/train_imitation_pytorch.py` (full train/eval loop using
`torch.optim.Adam`), `utils/checkpoint.py`, evaluation inside `PongEnv`, and
a **Phase 1 summary table** in `README.md`: Random baseline vs NumPy-NN vs
PyTorch-NN win rates.

```
git commit -m "Day 18: PyTorch imitation-learning training loop + checkpointing + Phase 1 summary"
```

### 2. Lesson

**📘 Lesson (read this first):**
Today assembles everything from Days 14-17 into one real training run.
Recall Day 14's mini-batch/epoch loop and train/test split — port that
same structure to PyTorch tensors instead of NumPy arrays (you can still
use Day 14's `train_test_split`/`iterate_minibatches` on the underlying
NumPy arrays, then convert each batch to a tensor right before feeding it
to the model). Recall Day 16's autograd explanation and Day 17's optimizer
deep dive — today those become three concrete lines that appear in every
PyTorch training loop you'll ever write: `optimizer.zero_grad()` (clear
previous gradients — PyTorch accumulates them by default, unlike your
NumPy version which recomputed fresh every call), `loss.backward()`
(autograd computing the chain rule for every parameter at once), and
`optimizer.step()` (Adam's update rule from Day 17).

One new, practical piece: a **checkpoint** is nothing more than a snapshot
of every weight and bias in the network at one point in time
(`model.state_dict()`), saved to disk so training progress is never lost.
Starting today, and for the rest of the course, you'll always save a
checkpoint after training and load it back in whenever you want to use or
continue training that agent — this is what makes Phase 2's self-play and
live human-learning features possible without retraining from scratch
every single time.

### 3. Assignment
- `training/train_imitation_pytorch.py`:
  ```python
  # TODO: load data/logged_games.npz; use Day 14's train_test_split
  # TODO: net = PongPolicyNet()
  # TODO: optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)   (Day 17's pick)
  # TODO: loss_fn = torch.nn.CrossEntropyLoss()
  # TODO: for each epoch, for X_batch, y_batch in iterate_minibatches(...):
  #         convert X_batch, y_batch to torch tensors (float32 states, long actions)
  #         optimizer.zero_grad()
  #         logits = net(states_batch)
  #         loss = loss_fn(logits, actions_batch)   # actions_batch: dtype long, NOT one-hot
  #         loss.backward()
  #         optimizer.step()
  ```
- `utils/checkpoint.py`:
  - `save_checkpoint(model, path)`: `torch.save(model.state_dict(), path)`.
  - `load_checkpoint(model, path)`: `model.load_state_dict(torch.load(path)); return model`.
- Evaluation: use `net(torch.tensor(state)).argmax()` as the action inside a
  live `PongEnv(render=True)` session against the bot, for ~30 episodes,
  and report win rate — directly comparable to Day 4's random-agent number
  and Day 15's NumPy win rate.
- Update `README.md` with a table:

  | Agent | Win rate vs bot |
  |---|---|
  | Random (Day 4) | ~X% |
  | NumPy NN, behavior cloning (Day 15) | ~Y% |
  | PyTorch NN, behavior cloning (Day 18) | ~Z% |

**Sanity Check:**
```python
import os
assert os.path.exists("checkpoints/imitation_pytorch.pt")
print(f"Day 18 OK -- Phase 1 complete. Win rate vs bot: {win_rate:.2%}")
print("You now have a working behavior-cloned agent AND you understand")
print("every layer of math underneath it, from dot products to autograd.")
```

**🔗 Further resources (optional, pick what helps):**
- No new resources today — if anything in the loop feels unclear, it's
  worth re-reading Days 14, 16, and 17's lessons side by side with this
  code, since today is purely their combination.

**✅ Concept Check:**
1. Why must `optimizer.zero_grad()` be called at the start of every
   training step?
2. Why save checkpoints, and what does that unlock for Phase 2?
3. What's the purpose of the Phase 1 results table you're adding to
   `README.md` today?

<details><summary>Click to check your answers</summary>

1. PyTorch accumulates (adds to) gradients by default rather than
   overwriting them — without clearing `.grad` at the start of each step,
   gradients from previous steps would incorrectly pile up on top of the
   new ones.
2. So training progress is never lost between runs. This unlocks Phase
   2's self-play (loading a trained agent to play against a frozen copy of
   itself) and live human-learning (fine-tuning an already-trained agent
   rather than starting from random weights every session).
3. It gives a clear, honest before/after comparison across every agent
   built in Phase 1 — exactly the kind of evidence a portfolio reviewer
   looks for, and a concrete number to try to beat once Phase 2's RL
   training begins.

</details>

---

## DAY 19 — Probability & Stochastic Policies

### 1. Milestone & GitHub Deliverable
`training/probability_warmup.py`: a hand-written categorical sampler,
empirically verified against the probabilities it was given.

```
git commit -m "Day 19: probability foundations — distributions, sampling, log-probability"
```

### 2. Lesson

**📘 Lesson (read this first):**
Phase 2 (starting Day 20) needs one more foundation: probability. A
**probability distribution** over a small set of discrete options (like our
3 Pong actions) is a list of numbers between 0 and 1 that sum to exactly 1,
representing "how likely is each option." `[0.7, 0.2, 0.1]` means "70%
confident the right move is action 0, 20% confident it's action 1," and so
on — this is exactly what Day 6's `softmax` produces from a network's raw
output numbers. A distribution over a small, fixed set of discrete outcomes
like this is specifically called a **categorical distribution**.

**Sampling** means picking one option at random, but *weighted* by these
probabilities — like a loaded die, not a fair one. Here's how you'd
actually implement this yourself, which is exactly today's assignment:
compute the **cumulative sum** of the probabilities — for `[0.7, 0.2,
0.1]`, that's `[0.7, 0.9, 1.0]` (each entry is the running total so far).
Draw one random number uniformly between 0 and 1 (`np.random.uniform()`).
Find the first cumulative-sum entry that's *greater than* your random
draw — that index is your sampled action. Intuitively, this carves up the
`[0, 1]` number line into three segments of lengths `0.7`, `0.2`, and
`0.1` — a uniformly random dart thrown at that line lands in each segment
exactly in proportion to its length, which is precisely what "70% chance of
action 0" means. If you repeat this process many times and count how often
each action gets picked, the observed frequencies will approach the true
probabilities as the sample count grows — this is the **law of large
numbers**, and you'll verify it directly in today's assignment.

Why does sampling matter for RL at all, rather than always just taking the
most-likely action? This is the **exploration** concept from
`GLOSSARY.md`: if a policy always played its current favorite action, it
could never discover that a different action might actually be better —
sampling keeps a controlled amount of randomness in play specifically so
the agent keeps trying alternatives throughout training (Day 20 onward).

The **expectation** (`E[...]` from `GLOSSARY.md`) of a distribution is its
long-run average outcome: `E[X] = Σ p(x)·x` — multiply each outcome by its
probability and add them up. For a weighted die with outcomes `[1, 2, 3]`
and probabilities `[0.5, 0.3, 0.2]`: `E[X] = 0.5(1) + 0.3(2) + 0.2(3) =
0.5+0.6+0.6 = 1.7`. "Expected reward" in RL (the entire training objective,
recall Day 4) is this exact same calculation applied to rewards instead of
die faces.

Finally, **log-probability**. `log()` of a probability shows up constantly
in ML for two concrete reasons. First, numerical stability: multiplying
many small probabilities together (e.g. across a long Pong episode)
produces an extremely tiny number computers struggle to represent
precisely, but `log(a×b) = log(a) + log(b)` turns that multiplication into
addition, which is far more numerically stable. Second, `log` is a
*strictly increasing* function — it never changes the relative ordering of
numbers — so "maximize the probability" and "maximize the log-probability"
always give the exact same answer, but the log version has much
better-behaved derivatives for gradient descent to work with (note also
that `log` of a number close to 1 is close to 0, while `log` of a number
close to 0 is a very large negative number — this steepness near zero is
part of why log-probability gradients are well-behaved for training). You
will see `log_prob` appear directly in Day 20's REINFORCE loss, computed by
`torch.distributions.Categorical(...).log_prob(action)` — which, note, is
doing precisely the sample-then-measure-its-probability process you're
hand-implementing today, just packaged into one object.

### 3. Assignment
`training/probability_warmup.py`:
```python
import numpy as np

def manual_categorical_sample(probs):
    # probs: a list/array like [0.7, 0.2, 0.1], summing to 1
    # TODO 1: compute the cumulative sum of probs (np.cumsum(probs))
    # TODO 2: draw one random number r = np.random.uniform(0, 1)
    # TODO 3: find the first index where cumulative_sum[index] > r
    #         (np.searchsorted(cumulative_sum, r) does this in one line,
    #         or write your own loop -- either is fine)
    # TODO 4: return that index as the sampled action

def expectation(outcomes, probs):
    # TODO: return sum(o * p for o, p in zip(outcomes, probs))

# TODO 5: call manual_categorical_sample(probs=[0.7, 0.2, 0.1]) 10,000 times,
#         count how often each of the 3 indices was returned, and divide by
#         10,000 to get empirical frequencies -- print them next to [0.7, 0.2, 0.1]
# TODO 6: call expectation([1, 2, 3], [0.5, 0.3, 0.2]) and confirm it prints 1.7
```

**Sanity Check:**
```python
import numpy as np
counts = [0, 0, 0]
for _ in range(10000):
    counts[manual_categorical_sample([0.7, 0.2, 0.1])] += 1
freqs = [c / 10000 for c in counts]
assert all(abs(f - p) < 0.03 for f, p in zip(freqs, [0.7, 0.2, 0.1])), "frequencies should roughly match probabilities"
assert abs(expectation([1, 2, 3], [0.5, 0.3, 0.2]) - 1.7) < 1e-9
print(f"Day 19 OK -- empirical frequencies {freqs} closely match [0.7, 0.2, 0.1].")
```

**🔗 Further resources (optional, pick what helps):**
- **Khan Academy — "Probability" unit, introductory videos on discrete
  distributions and expected value** — if the die-roll framing needs more
  worked examples.
- Search **"law of large numbers explained"** for a short visual intuition
  builder if the empirical-frequency sanity check's result still feels
  surprising.

**✅ Concept Check:**
1. What is a categorical distribution, concretely, in terms of the numbers
   that define it?
2. Why does sampling an action (rather than always picking the top one)
   matter for training an RL agent?
3. What two practical reasons make `log_prob` preferable to a raw
   probability?

<details><summary>Click to check your answers</summary>

1. A list of numbers, one per possible discrete outcome, all between 0 and
   1, summing to exactly 1 — each number is that outcome's probability.
2. It keeps exploration alive — a policy that always took its current
   favorite action could never discover a better alternative it hasn't
   tried; sampling lets the agent occasionally try other actions during
   training.
3. Numerical stability (turning the multiplication of many small
   probabilities into addition, avoiding underflow) and better-behaved
   gradients for optimization, while `log`'s strictly-increasing property
   guarantees maximizing log-probability gives the same answer as
   maximizing the raw probability.

</details>

---

## DAY 20 — Policy Gradients Theory & REINFORCE Agent Skeleton

### 1. Milestone & GitHub Deliverable
`models/policy_gradient.py` with `REINFORCEAgent.__init__`,
`select_action`, and `compute_returns` implemented (the *update* math comes
Day 21). Test it by having it pick actions in a live `PongEnv` episode and
print the computed returns.

```
git commit -m "Day 20: REINFORCE agent skeleton — action sampling + discounted returns"
```

### 2. Lesson

**📘 Lesson (read this first):**
Behavior cloning (Days 13-18) needed a teacher to copy. **Policy
gradients** need no teacher at all — only the reward signal the
environment already gives you (recall Day 4's reward definition). The core
idea: let your network output a probability over actions (via
softmax/logits, exactly like Day 6 and Day 16), **sample** an action from
that distribution using exactly the mechanism you hand-built on Day 19
rather than always taking the top pick, play out the rest of the episode,
and see what total reward resulted. If the episode ended well (you won the
point), nudge the network to make every action you took during that episode
*more* likely next time. If it ended badly, nudge those same actions to be
*less* likely. "Reinforce the actions that led to a good outcome" is
literally where the algorithm's name comes from.

Two pieces of plumbing make this precise, and you already have the
foundations for both from Day 19. First, the **discounted return** `G_t`
at timestep `t` is the total future reward from that point on, with
`gamma` (recall `GLOSSARY.md`, e.g. `0.99`) discounting rewards further in
the future: `G_t = r_t + gamma*r_{t+1} + gamma^2*r_{t+2} + ...`. In Pong,
reward is 0 every frame except the very last frame of the episode (±1,
Day 4), so `G_t` for every single frame in that episode equals
`gamma^(T-1-t) * final_reward` — frames closer to the point being scored get
credited more than frames at the very start of a long rally, which matches
intuition. Second, the **log-probability** of the action you actually
sampled, `log(pi(a_t | s_t))` (recall Day 19's explanation of why `log` is
used here), measures "how confident was my policy in the move I just
made." The policy-gradient theorem (we won't derive the full proof — that's
graduate-level calculus of variations, you only need the *result*, much
like you used the softmax+cross-entropy shortcut from Day 10 without
re-deriving every step from research papers) says: to make good actions
more likely, perform gradient ASCENT (recall Day 9's gradient-descent
direction logic, just flipped) on `log_prob(a_t) * G_t`, summed over the
whole episode. Framed as something PyTorch can minimize (as it always
minimizes by default), this becomes the **loss**:
`loss = -mean(log_prob_t * G_t)` — the minus sign turns "ascend" into
"descend."

### 3. Assignment
`models/policy_gradient.py`:
```python
import torch
import torch.nn as nn
import torch.distributions as distributions
from models.pytorch_mlp import PongPolicyNet   # reuse Day 16!

class REINFORCEAgent:
    def __init__(self, input_dim=5, hidden_dim=32, output_dim=3, gamma=0.99, lr=1e-3):
        # TODO: self.net = PongPolicyNet(input_dim, hidden_dim, output_dim)
        # TODO: self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)  (Day 17's pick)
        # TODO: self.gamma = gamma
        # TODO: self.log_probs = []   # cleared every episode
        # TODO: self.rewards = []     # cleared every episode

    def select_action(self, state):
        # TODO: convert state (np.ndarray (5,)) to a torch tensor, add batch dim -> (1,5)
        # TODO: logits = self.net(state_tensor)
        # TODO: dist = distributions.Categorical(logits=logits)
        #       # this packages Day 6's softmax + Day 19's sampling mechanism into one object
        # TODO: action = dist.sample()
        # TODO: log_prob = dist.log_prob(action)
        # TODO: self.log_probs.append(log_prob)
        # TODO: return action.item()   # plain int, to pass into env.step()

    def store_reward(self, reward):
        # TODO: self.rewards.append(reward)

    def compute_returns(self):
        # TODO: G = 0; returns = []
        # TODO: loop over self.rewards IN REVERSE: G = r + self.gamma * G; returns.insert(0, G)
        # TODO: convert returns to a torch tensor, shape (T,)
        # TODO: return returns
```

**Sanity Check:**
```python
from models.policy_gradient import REINFORCEAgent
from env.pong_env import PongEnv

agent = REINFORCEAgent()
env = PongEnv(render=False)
state = env.reset()
done = False
while not done:
    action = agent.select_action(state)
    state, reward, done, info = env.step(action)
    agent.store_reward(reward)

returns = agent.compute_returns()
assert len(agent.log_probs) == len(agent.rewards) == len(returns)
assert returns[-1].item() == agent.rewards[-1], "last return should equal the last (undiscounted) reward"
print(f"Day 20 OK -- episode length {len(returns)}, final return {returns[0].item():.3f}")
```

**🔗 Further resources (optional, pick what helps):**
- **Andrej Karpathy — "Deep Reinforcement Learning: Pong from Pixels"**
  (karpathy.github.io/2016/05/31/rl/) — read the "Policy Gradients"
  section in full now (skip the CNN/pixel parts; your state is already 5
  clean numbers, which makes this version considerably easier).
- **Hugging Face Deep RL Course, Unit 4 (Policy Gradients)**
  (huggingface.co/learn/deep-rl-course) — the "REINFORCE" page walks
  through exactly the return/log-prob math above with diagrams.

**✅ Concept Check:**
1. Why sample an action instead of always picking the most likely one
   during training?
2. Why does `G_t` discount future rewards with `gamma`?
3. If `G_t` for a given timestep is negative, what does the REINFORCE loss
   push the network to do with that action's log-probability?

<details><summary>Click to check your answers</summary>

1. Exploration (Day 19) — if the agent always picked its current favorite
   action, it could never discover a better strategy it hasn't tried yet.
2. Rewards further in the future are less certain to be *caused by* the
   current action — discounting reflects that an action is more
   responsible for what happens soon after it than for what happens much
   later.
3. It pushes that action's log-probability *down* (makes it less likely in
   future), since `loss = -mean(log_prob * G_t)` is minimized by decreasing
   `log_prob` when `G_t` is negative.

</details>

---

## DAY 21 — The REINFORCE Update & First Training Run

### 1. Milestone & GitHub Deliverable
`REINFORCEAgent.update()` implemented, plus `training/train_reinforce.py`
running hundreds of episodes end-to-end, saving a loss curve and a
rolling win-rate curve.

```
git commit -m "Day 21: REINFORCE update rule implemented + first full training run"
```

### 2. Lesson

**📘 Lesson (read this first):**
You now have everything `update()` needs from Day 20: a list of
`log_prob`s (one per action taken this episode) and a matching list of
`G_t`s (one per timestep, from `compute_returns`). The loss is one line:
`loss = -mean(log_prob_t * G_t for each t)`. Then it's the exact same
3-line PyTorch ritual from Day 18: `optimizer.zero_grad()`,
`loss.backward()`, `optimizer.step()` (Day 17's Adam, doing the update).
Trace through what this actually does to the network's behavior: if `G_t`
was positive (the episode ended in a win), `-log_prob_t * G_t` is minimized
by making `log_prob_t` *larger* (more confident, i.e. more likely to
repeat that action) — exactly the "reinforce good actions" idea from Day
20, now written as calculus the optimizer can act on. If `G_t` was
negative (you lost the point), the same loss term pushes `log_prob_t` down
instead.

One practical wrinkle you'll notice almost immediately: REINFORCE is
**noisy**. A single episode's outcome is heavily influenced by exactly
where the ball happened to bounce (recall Day 19's sampling randomness), so
loss curves for policy-gradient methods look much choppier than the smooth
descending curves from Phase 1 (Days 11-18) — that's expected, not a bug.
Track **win rate over a rolling window** (e.g. the last 50 episodes)
rather than raw episode-by-episode reward, since that's a far more honest
signal of whether the policy is actually improving underneath the noise.

### 3. Assignment
- `REINFORCEAgent.update(self)`:
  ```python
  # TODO: returns = self.compute_returns()
  # TODO: (optional but recommended) normalize: returns = (returns - returns.mean()) / (returns.std() + 1e-8)
  # TODO: log_probs_tensor = torch.stack(self.log_probs)
  # TODO: loss = -(log_probs_tensor * returns).mean()
  # TODO: self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
  # TODO: clear self.log_probs and self.rewards for the next episode
  # TODO: return loss.item()
  ```
- `training/train_reinforce.py`: loop for ~2000-5000 episodes:
  ```python
  # TODO: state = env.reset()
  # TODO: loop: action = agent.select_action(state); state, reward, done, info = env.step(action)
  #             agent.store_reward(reward)
  #       until done
  # TODO: loss = agent.update()
  # TODO: track win (1 if info['who_scored']=='right' else 0) in a rolling list of last 50
  # TODO: every ~100 episodes, print rolling win rate; every ~500, save checkpoint
  ```
- Plot both the loss curve and a rolling win-rate curve with Day 12's
  `utils/plotting.py`.

**Sanity Check:**
```python
assert len(win_history) >= 100
recent_winrate = sum(win_history[-100:]) / 100
print(f"Day 21 OK -- rolling win rate after training: {recent_winrate:.2%}")
# Expect this to climb above Day 4's random baseline within the first
# few hundred episodes, even if it's noisy -- don't expect monotonic improvement.
```

**🔗 Further resources (optional, pick what helps):**
- **Hugging Face Deep RL Course, Unit 4** — the "Let's code it" PyTorch
  REINFORCE implementation page walks through almost this exact
  `update()` method line by line.
- **Spinning Up in Deep RL (OpenAI), "Intro to Policy Optimization"**
  (spinningup.openai.com) — skim "Deriving the Simplest Policy Gradient"
  for another framing of the same math.

**✅ Concept Check:**
1. Why is REINFORCE's loss curve expected to look much choppier than
   Phase 1's supervised loss curves?
2. Why track rolling win rate over the last ~50 episodes instead of
   reading the raw per-episode reward?
3. What are the three PyTorch calls that make up essentially every
   training update, in order?

<details><summary>Click to check your answers</summary>

1. Each episode's outcome depends heavily on randomness (exactly where the
   ball bounced, which action got sampled per Day 19) — this is inherent
   noise in the reward signal, unlike supervised learning's fixed,
   consistent labels.
2. A rolling average smooths out single-episode randomness, giving a
   clearer trend of whether the policy is genuinely improving over time.
3. `optimizer.zero_grad()`, then `loss.backward()`, then
   `optimizer.step()`.

</details>

---

## DAY 22 — Reducing Variance: Baselines & Reward Normalization

### 1. Milestone & GitHub Deliverable
Update `REINFORCEAgent` with a running baseline and a `set_lr` method, and
re-run training to compare stability against Day 21's raw version.

```
git commit -m "Day 22: variance-reduced REINFORCE via running baseline + settable LR"
```

### 2. Lesson

**📘 Lesson (read this first):**
REINFORCE as built on Day 21 works, but it's statistically noisy in a
specific, fixable way. Imagine your agent has a lucky streak of wins by
chance — every action from that streak gets reinforced, even ones that
weren't actually good decisions, just lucky ones. A **baseline** fixes this
by subtracting a reference value from every return before using it in the
loss: instead of reinforcing based on raw `G_t`, you reinforce based on
`G_t - baseline` — "was this episode better or worse than *average*?"
rather than "was the raw outcome positive?" You already did a simple
version of this on Day 21 when you normalized returns via `(returns -
returns.mean()) / returns.std()` — that mean-subtraction step IS a
baseline, just computed fresh within each single episode's batch of
returns.

Today's refinement: track a **running baseline** that persists *across*
many episodes rather than being recomputed from scratch each time,
using the same "momentum" idea from Day 17's optimizer lesson (a weighted
running average that smoothly tracks recent performance rather than
jumping around). Subtracting a baseline that doesn't depend on the action
taken is mathematically guaranteed not to bias the gradient (it doesn't
change *which direction* you're nudging the weights, since it shifts every
action's signal by the same amount), while dramatically reducing the
variance of the gradient estimate — in practice, faster, more stable
convergence. This is a very general technique that scales all the way up
to state-of-the-art RL algorithms under names like "advantage estimation."

### 3. Assignment
- Extend `REINFORCEAgent` to track a running baseline across episodes:
  ```python
  # TODO: in __init__, add self.baseline = 0.0 and self.baseline_momentum = 0.95
  # TODO: in update(), BEFORE subtracting the batch mean:
  #       episode_return = sum of the ORIGINAL (undiscounted) rewards this episode
  #       self.baseline = self.baseline_momentum * self.baseline + (1 - self.baseline_momentum) * episode_return
  #       advantages = returns - self.baseline   # use this in the loss instead of raw returns
  ```
- Add `agent.set_lr(new_lr)` now too (you'll need it Day 27 for safe
  human-play fine-tuning): `for g in self.optimizer.param_groups: g['lr'] = new_lr`.
- Re-run `train_reinforce.py` with this change for the same number of
  episodes as Day 21, and compare: does the win-rate curve look smoother,
  or reach a higher plateau faster?

**Sanity Check:**
```python
agent = REINFORCEAgent()
assert hasattr(agent, "baseline")
assert hasattr(agent, "set_lr")
agent.set_lr(1e-4)
assert agent.optimizer.param_groups[0]['lr'] == 1e-4
print("Day 22 OK -- running baseline + settable learning rate wired in.")
```

**🔗 Further resources (optional, pick what helps):**
- **Spinning Up in Deep RL — "Intro to Policy Optimization"**, the
  "Baselines" subsection specifically.
- **Lilian Weng's blog, "Policy Gradient Algorithms"**
  (lilianweng.github.io) — the "REINFORCE with Baseline" section.

**✅ Concept Check:**
1. What specific problem does subtracting a baseline from returns solve?
2. Why doesn't subtracting an action-independent baseline introduce bias
   into the gradient?
3. Why use a running, momentum-averaged baseline across many episodes
   rather than just the mean of one episode's own returns?

<details><summary>Click to check your answers</summary>

1. It reduces the *variance* of the gradient estimate — without it, a
   lucky streak of wins reinforces every action taken during it, even
   actions that weren't actually good decisions, just fortunate ones.
2. Because it doesn't depend on which action was taken, it shifts every
   action's signal by the same amount — it changes the scale/center of the
   reward signal, not which direction is relatively better, so the
   direction of the gradient (and what gets reinforced) is unchanged.
3. A single episode's returns are themselves a noisy, small sample; a
   running average across many episodes gives a much more stable "what's
   normal performance lately" reference point to compare against.

</details>

---

## DAY 23 — Train REINFORCE to Convergence & Benchmark Against Phase 1

### 1. Milestone & GitHub Deliverable
A fully trained REINFORCE checkpoint (`checkpoints/reinforce_v1.pt`), and
an updated `README.md` results table comparing it against Random (Day 4),
NumPy-BC (Day 15), and PyTorch-BC (Day 18).

```
git commit -m "Day 23: REINFORCE agent trained to convergence vs bot, benchmarked"
```

### 2. Lesson

**📘 Lesson (read this first):**
Today is deliberately light on new math and heavy on the *practice* of
training RL agents, which is its own skill. A few things to know going in:
RL training runs are **much** less stable than supervised learning —
expect win rate to improve, plateau, sometimes dip, then improve again,
directly because of the noise discussed on Day 21. Patience and logging
matter more than constantly tweaking the algorithm. Two practical levers
if training stalls: (1) **learning rate** — if the win-rate curve is
wildly erratic, lower `lr` (e.g. `1e-3` → `3e-4`); if it's barely moving
after thousands of episodes, it may be too low. (2) **entropy** — a policy
that converges too quickly to always picking the same action loses the
ability to explore (recall Day 19's exploration concept); some
implementations add a small "entropy bonus" to the loss that rewards
keeping some randomness in the policy. You don't need to implement this
today, just recognize the symptom (your agent always picks the same
action, win rate stuck near the random baseline) if you see it.

### 3. Assignment
- Train for a long run (aim for 5,000-10,000 episodes; run with
  `render=False` for speed — this env already supports it).
- Evaluate the final policy with sampling turned OFF: once trained, use
  `argmax` over the logits instead of `Categorical.sample()` for
  evaluation, since you want the policy's *best* guess, not an
  exploratory random sample (recall Day 19's training-vs-evaluation
  distinction). Add an `evaluate=True` flag to `select_action` to toggle
  this.
- Run a 100-episode evaluation (no exploration, no learning) and record
  the win rate vs. the bot.
- Update the `README.md` results table from Day 18 with a new row.

**Sanity Check:**
```python
# evaluation loop, agent.select_action(state, evaluate=True) for all 100 episodes
assert 0.0 <= final_winrate <= 1.0
print(f"Day 23 OK -- REINFORCE final win rate vs bot: {final_winrate:.2%}")
print("Compare this to Day 18's PyTorch behavior-cloning win rate --")
print("REINFORCE should be capable of SURPASSING the bot it was never shown,")
print("unlike the Day 18 agent, which could only approach the bot's skill.")
```

**🔗 Further resources (optional, pick what helps):**
- **Spinning Up in Deep RL — "Part 3: Intro to Policy Optimization"**, the
  "Exploration vs. Exploitation" discussion.
- Browse a few GitHub issues/discussions on any `REINFORCE Pong` repo
  search — reading how others describe "it trains, then plateaus, then
  jumps" is reassuring context for what you'll observe yourself today.

**✅ Concept Check:**
1. If the win-rate curve looks wildly erratic during training, what's the
   first hyperparameter you should try lowering?
2. Why evaluate the trained policy using `argmax` instead of sampling?
3. Why is REINFORCE capable of eventually surpassing the bot it trained
   against, unlike the Day 18 behavior-cloning agent?

<details><summary>Click to check your answers</summary>

1. The learning rate.
2. During evaluation you want the policy's single best/most confident
   action, not an exploratory random sample — sampling is for *training*
   exploration, not for measuring final performance.
3. REINFORCE learns directly from win/loss reward, not by copying a fixed
   teacher's behavior — its skill ceiling is whatever reward-maximizing
   strategy it can discover, not capped by any one opponent's skill level
   (recall Day 13's behavior-cloning ceiling discussion).

</details>

---

## DAY 24 — Self-Play Theory & the Frozen-Opponent Mechanism

### 1. Milestone & GitHub Deliverable
`training/train_selfplay.py` skeleton: load the agent twice (one
trainable, one frozen opponent), play them against each other, with the
snapshot-update logic stubbed for Day 25 to finish.

```
git commit -m "Day 24: self-play scaffolding — trainable agent vs frozen opponent snapshot"
```

### 2. Lesson

**📘 Lesson (read this first):**
Training against the fixed, predictable bot has a ceiling: once your agent
reliably beats it, there's nothing left to learn from that opponent. The
natural next step is **self-play** — have the agent play against a copy of
*itself*. But there's a subtle trap: if both paddles are controlled by the
*same* network, updating live, both sides are changing simultaneously and
chasing a moving target — training becomes wildly unstable, like two
people trying to learn to dance by only ever watching each other move (both
of you are changing style every second, so neither of you has anything
stable to adapt to). The fix used by essentially every successful
self-play system (AlphaGo included, in a much more sophisticated form) is
to play the trainable agent against a **frozen snapshot** of itself — a
separate copy of the network whose weights are *not* being updated during
these games. Your trainable agent controls the right paddle as usual; the
frozen snapshot controls the left paddle, using `env.get_state(side="left")`
— the mirrored view already built into `env/pong_env.py` (provided Day 1)
for exactly this purpose — so the *same* network architecture can
meaningfully control either side. You track the trainable agent's win rate
against this frozen opponent over a rolling window (recall Day 21's
rolling-window logic), and **only when it exceeds 60%**, you copy the
trainable agent's current weights into the frozen opponent — a fresh,
slightly-tougher "snapshot" to train against next. This creates a natural
curriculum: the agent is always playing someone just slightly behind its
own current skill level, never someone frozen in place forever, and never
someone changing out from under it mid-game.

### 3. Assignment
- `training/train_selfplay.py`:
  ```python
  # TODO: trainable_agent = REINFORCEAgent()       # being updated
  # TODO: frozen_agent = REINFORCEAgent()           # weights copied in, never trained
  # TODO: frozen_agent.net.load_state_dict(trainable_agent.net.state_dict())  # start identical

  def play_selfplay_episode(env, trainable_agent, frozen_agent):
      # TODO: reset env
      # TODO: loop until done:
      #   right_state = env.get_state(side="right")
      #   left_state  = env.get_state(side="left")
      #   right_action = trainable_agent.select_action(right_state)
      #   left_action  = frozen_agent.select_action(left_state, evaluate=True)  # frozen = no exploration needed
      #   BUT: env.step(action) only accepts ONE action (for the right paddle) --
      #        you'll need to extend PongEnv OR (simpler) directly set
      #        env.opponent_policy = "static" and manually drive env._move_paddle(left_action, side="left")
      #        before calling env.step(right_action). Read pong_env.py's step()
      #        source to see exactly where opponent movement happens, so you
      #        can replicate it for an opponent that is itself a neural net
      #        instead of the rule-based bot.
      # TODO: trainable_agent.store_reward(reward) as usual
      # TODO: return 1 if trainable_agent won else 0
  ```
- This is intentionally the trickiest plumbing day of the whole course:
  you're repurposing an env built for "agent vs. bot/human" into "agent vs.
  agent." Read `_move_paddle` and `_opponent_action` in `pong_env.py`
  carefully — you are writing your own version of `_opponent_action` that
  asks a neural network instead of the rule-based bot.
- Leave the **snapshot update condition** (`if rolling_winrate > 0.6: ...`)
  as a `# TODO` — Day 25 implements the full training loop around this.

**Sanity Check:**
```python
# frozen_agent and trainable_agent should start with identical weights:
import torch
t_params = list(trainable_agent.net.parameters())
f_params = list(frozen_agent.net.parameters())
assert all(torch.equal(t, f) for t, f in zip(t_params, f_params))
print("Day 24 OK -- frozen opponent correctly initialized as an exact copy.")
```

**🔗 Further resources (optional, pick what helps):**
- **OpenAI Five blog post** (openai.com/index/openai-five/) — skim the
  "Self-play" section for the real-world version of this idea at huge
  scale.
- Search **"self-play reinforcement learning frozen opponent"** for a few
  blog explainers; the vocabulary ("frozen opponent," "league,"
  "snapshot") recurs across most of them.

**✅ Concept Check:**
1. Why is training two simultaneously-updating copies of the same network
   against each other unstable?
2. What condition triggers a frozen-opponent snapshot update?
3. Why does `get_state(side="left")` need to exist at all?

<details><summary>Click to check your answers</summary>

1. Both sides are changing at once — neither network ever has a stable,
   consistent opponent to adapt to, since the "opponent" it saw last game
   may already be different by the next one.
2. The trainable agent's rolling win rate against the *current* frozen
   snapshot exceeding 60% over the tracked window.
3. It lets the exact same network meaningfully control either paddle by
   giving it a consistent, mirrored point of view — "the ball/paddle
   relative to me" looks the same whether "me" is the left or right
   paddle.

</details>

---

## DAY 25 — Full Self-Play Training Loop with Snapshot Updates

### 1. Milestone & GitHub Deliverable
Complete `train_selfplay.py` training loop with the 60%-winrate snapshot
trigger, a saved rally-length chart, and a saved win-rate-vs-frozen-opponent
chart.

```
git commit -m "Day 25: full self-play loop with automatic opponent snapshotting"
```

### 2. Lesson

**📘 Lesson (read this first):**
Today's new concept is small but important: **what metric tells you
self-play is actually working?** Win rate against the *current* frozen
snapshot will oscillate around 50-60% by design — that's the trigger
threshold, not a measure of overall skill (every time the agent crosses
60%, the opponent gets upgraded to match, so the 50-60% band is actually
the *expected steady state*, not stagnation). The metric that reveals real
progress is **average rally length** — how many frames does the ball stay
in play before someone misses? Two agents of similar, low skill will have
short, erratic rallies. As both sides of a self-play system improve,
rallies tend to get longer (both paddles get better at returning shots)
before eventually a meta-strategy might shorten them again (if one side
learns to consistently hit unreturnable shots). Track and plot it over the
*entire* training run, independent of any single snapshot — if it's
trending upward over thousands of episodes, something is being learned,
snapshot oscillations notwithstanding.

### 3. Assignment
- Finish `train_selfplay.py`:
  ```python
  # TODO: rolling_winrate_window = []   # last 50 episodes' wins vs CURRENT frozen snapshot
  # TODO: rally_lengths = []            # one entry per episode, across the whole run

  # TODO: for episode in range(num_iterations):
  #    result, episode_length = play_selfplay_episode(env, trainable_agent, frozen_agent)
  #    trainable_agent.update()
  #    rolling_winrate_window.append(result); keep only last 50
  #    rally_lengths.append(episode_length)
  #    if len(rolling_winrate_window) == 50 and mean(rolling_winrate_window) > 0.6:
  #        frozen_agent.net.load_state_dict(trainable_agent.net.state_dict())
  #        rolling_winrate_window.clear()
  #        save_checkpoint(trainable_agent.net, f"checkpoints/selfplay_snapshot_{episode}.pt")
  #        print(f"Snapshot updated at episode {episode}")
  ```
- Plot `rally_lengths` over the whole run (not just within one snapshot
  window) and the rolling win-rate-vs-current-snapshot curve, using Day
  12's plotting utilities.
- Run for at least 3,000-5,000 episodes and confirm at least 2-3 snapshot
  updates occur (if none occur, the agent isn't improving against its
  opponent — revisit Day 22's learning rate or baseline settings).

**Sanity Check:**
```python
assert len(rally_lengths) >= 3000
assert snapshot_update_count >= 1, "if zero snapshot updates happened, training likely isn't progressing"
print(f"Day 25 OK -- {snapshot_update_count} snapshot updates occurred over {len(rally_lengths)} episodes.")
```

**🔗 Further resources (optional, pick what helps):**
- **OpenAI's "Competitive self-play" blog post**
  (openai.com/index/competitive-self-play/) — the "measuring progress in
  self-play" section discusses exactly this issue (win rate against a
  *moving* opponent being misleading) in a different environment.

**✅ Concept Check:**
1. Why isn't win rate against the *current* frozen snapshot a great
   overall progress metric for self-play?
2. What's a better metric for tracking overall self-play progress across
   the whole run?
3. What would it mean if zero snapshot updates occurred over thousands of
   training episodes?

<details><summary>Click to check your answers</summary>

1. By design, the opponent gets upgraded to match every time win rate
   crosses 60% — so win rate against the *current* opponent is expected to
   oscillate around that threshold regardless of how much overall skill
   has actually improved.
2. Average rally length, tracked across the entire run (not reset per
   snapshot) — if it trends upward over thousands of episodes, both sides
   are genuinely getting better at returning shots.
3. The trainable agent isn't improving against its opponent at all —
   likely worth revisiting the learning rate or baseline settings from
   Day 22.

</details>

---

## DAY 26 — Designing `play.py`: Modes, Architecture & the Continuous-Learning Loop

### 1. Milestone & GitHub Deliverable
`play.py` with working `vs_bot` and `watch` (agent vs. frozen snapshot,
rendered, no learning) modes, driven by `argparse`. Human and
continuous-self-play modes are stubbed for Days 27-28.

```
git commit -m "Day 26: play.py CLI skeleton with vs_bot and watch modes"
```

### 2. Lesson

**📘 Lesson (read this first):**
`play.py` is the single entry point that ties the entire project together
— the kind of polished, runnable demo a portfolio reviewer will actually
try. Today's job is purely architectural: decide the shape of the program
before adding the trickiest feature (live human learning, Day 27). A clean
design has one function per mode, all sharing the same underlying
`REINFORCEAgent` and `PongEnv`, selected via a command-line flag like
`python play.py --mode vs_bot` or `python play.py --mode watch`. The
`watch` mode (agent vs. its own latest frozen snapshot, rendered, no
learning happening) is a cheap but highly effective portfolio asset — it's
the demo GIF/video you'll put at the top of your `README.md`. Keeping each
mode's function small and focused — just wiring together pieces you've
already built in Days 20-25 (`select_action`, `env.step`, `update`) — is
what makes tomorrow's continuous-learning feature a small addition rather
than a rewrite.

### 3. Assignment
- `play.py`:
  ```python
  import argparse
  from env.pong_env import PongEnv
  from models.policy_gradient import REINFORCEAgent
  from utils.checkpoint import load_checkpoint

  def play_vs_bot(agent, episodes=10):
      # TODO: render=True PongEnv(opponent_policy="bot"), loop episodes using
      # agent.select_action(state, evaluate=True) -- no learning in this mode
      pass

  def watch_selfplay(agent, frozen_agent, episodes=10):
      # TODO: reuse your Day 24/25 play_selfplay_episode logic, but render=True
      # and evaluate=True for BOTH sides -- pure demo, no training happening
      pass

  def play_vs_human(agent):
      # TODO (Day 27): stub for now, just `raise NotImplementedError`
      pass

  def continuous_self_play(agent):
      # TODO (Day 28): stub for now, just `raise NotImplementedError`
      pass

  if __name__ == "__main__":
      parser = argparse.ArgumentParser()
      parser.add_argument("--mode", choices=["vs_bot", "watch", "vs_human", "self_play"], required=True)
      parser.add_argument("--checkpoint", type=str, default="checkpoints/selfplay_latest.pt")
      args = parser.parse_args()
      # TODO: build agent = REINFORCEAgent(); load_checkpoint(agent.net, args.checkpoint)
      # TODO: dispatch to the right function based on args.mode
  ```

**Sanity Check:**
```bash
python play.py --mode vs_bot --checkpoint checkpoints/reinforce_v1.pt
# should open a render window and play 10 episodes with NO weight updates happening
```
```python
print("Day 26 OK -- play.py runs vs_bot and watch modes from the command line.")
```

**🔗 Further resources (optional, pick what helps):**
- Python's official **`argparse` tutorial**
  (docs.python.org/3/howto/argparse.html) — just enough to build a
  `--mode` flag with a handful of valid choices and an optional
  `--checkpoint` path argument.

**✅ Concept Check:**
1. Why keep each `play.py` mode as a thin function calling existing
   Day 20-25 pieces, rather than writing fresh logic for each mode?
2. What's the specific purpose of the `watch` mode, distinct from the
   other three?

<details><summary>Click to check your answers</summary>

1. It avoids duplicating logic across modes, and keeps the codebase small
   enough that adding Day 27's live human-learning feature is a small
   addition on top of existing pieces, rather than a risky rewrite.
2. A no-learning, rendered demo of the agent playing its latest frozen
   snapshot — purely for showcasing the project (e.g. recording a GIF for
   your README), with zero risk of accidentally modifying the checkpoint.

</details>

---

## DAY 27 — Safe Live Learning: Human-vs-AI with Buffered, Low-LR Updates

### 1. Milestone & GitHub Deliverable
`training/train_human_loop.py` implementing buffered human-play
fine-tuning; wire it into `play.py --mode vs_human`.

```
git commit -m "Day 27: safe live human-vs-AI continuous learning with buffered low-LR updates"
```

### 2. Lesson

**📘 Lesson (read this first):**
Letting the agent update its weights after literally every single frame of
play against you introduces two problems. First, **variance** (recall Day
21): one human game is a tiny, noisy sample — updating on it immediately
reintroduces the exact instability Day 22's baseline work fixed. Second,
and more serious: **catastrophic forgetting** — a close cousin of Day 14's
overfitting concept, but now across *time* rather than across a single
dataset split. A network fine-tuned with too large a learning rate on a
small new batch of data can overwrite previously-learned behavior
disastrously fast, especially when that new data (your specific playstyle)
is narrow and different from what it trained on before (self-play against
itself).

Two safeguards fix both problems at once, and you already have the tools
for them. First, **buffer several games before updating**: collect the
`(log_prob, reward)` data from 5-10 full human-vs-AI episodes before
calling `update()` even once — this is the exact same statistical logic as
Day 14's mini-batching, just across whole games instead of individual data
rows: more samples before any update averages out noise. Second,
**drastically reduce the learning rate** for this fine-tuning phase — use
`agent.set_lr(1e-4)` (Day 22's addition) instead of whatever rate it
trained with before (typically `1e-3`). A 10x smaller learning rate means
each update nudges the weights only slightly, adapting gradually toward
your playstyle instead of violently overwriting everything the agent
already knows. This recipe — buffer more data, use a much smaller learning
rate — is the standard approach anytime you fine-tune an already-trained
model on a small new slice of data, applicable far beyond Pong.

### 3. Assignment
`training/train_human_loop.py`:
```python
def run_human_training_session(agent, env, num_games=8, finetune_lr=1e-4):
    # TODO: original_lr = agent.optimizer.param_groups[0]['lr']
    # TODO: agent.set_lr(finetune_lr)
    # TODO: for game in range(num_games):
    #     env.opponent_policy = "human"   # left paddle = YOU via W/S keys
    #     play one episode: agent.select_action(right state), env.step(...),
    #     agent.store_reward(reward), rendering every frame so you can actually play
    #     DO NOT call agent.update() yet -- just accumulate log_probs/rewards
    #     across ALL num_games episodes before updating once
    # TODO: after all num_games episodes: loss = agent.update()
    # TODO: agent.set_lr(original_lr)   # restore for any later non-human training
    # TODO: save_checkpoint(agent.net, "checkpoints/human_adapted_latest.pt")
    # TODO: return loss
```
Note: `REINFORCEAgent.update()` as built on Day 21/22 already clears
`self.log_probs`/`self.rewards` AFTER one call — for this multi-episode
buffering to work, make sure `select_action`/`store_reward` keep
*appending* across all `num_games` episodes without any `update()` call in
between, so the final single `update()` call sees the whole buffered batch
at once. Wire `play.py`'s `play_vs_human` function to call this.

**Sanity Check:**
```python
# After playing a session of 8 games vs the AI:
import os
assert os.path.exists("checkpoints/human_adapted_latest.pt")
print(f"Day 27 OK -- fine-tuned on {num_games} buffered human games at lr={finetune_lr}.")
print("Play another vs_bot evaluation afterward -- win rate vs the BOT should not")
print("have collapsed, confirming no catastrophic forgetting occurred.")
```

**🔗 Further resources (optional, pick what helps):**
- Search **"catastrophic forgetting neural networks"** for a couple of
  short explainer articles/diagrams.
- **Spinning Up in Deep RL — glossary entry on "on-policy" algorithms** —
  REINFORCE is on-policy (recall `GLOSSARY.md`), meaning it can only learn
  from data generated by (close to) its current policy, which is exactly
  why buffering a *few* recent human games works but reusing very old,
  stale data would not.

**✅ Concept Check:**
1. Why buffer several human games before calling `update()`, instead of
   updating after every single game?
2. Why use a much smaller learning rate (`1e-4`) specifically for human
   fine-tuning, rather than the rate used during self-play training?
3. How do you verify that catastrophic forgetting didn't happen after a
   human-play fine-tuning session?

<details><summary>Click to check your answers</summary>

1. A single game is a small, noisy sample of your playstyle — buffering
   several games averages out that noise before updating, the same
   statistical logic as mini-batching in Day 14.
2. A much smaller learning rate means each update only nudges the weights
   slightly toward the new data, adapting gradually instead of violently
   overwriting everything the agent already learned during self-play.
3. Re-run a `vs_bot` evaluation (no learning) afterward and confirm the
   win rate against the bot hasn't collapsed compared to before the human
   session.

</details>

---

## DAY 28 — Finishing `play.py`: Self-Play Mode & the Full Continuous-Learning Agent

### 1. Milestone & GitHub Deliverable
`play.py` fully complete: all four modes (`vs_bot`, `watch`, `vs_human`,
`self_play`) working, auto-saving weights after every learning session.

```
git commit -m "Day 28: play.py complete — all modes wired, auto-saves weights every session"
```

### 2. Lesson

**📘 Lesson (read this first):**
Today has almost no new math — it's integration and engineering, which is
just as real a skill as the math has been. The `self_play` mode in
`play.py` is different from Day 25's `train_selfplay.py` in one subtle but
important way: Day 25 was a long *offline* training script you run once
and walk away from; `play.py --mode self_play` should be something you can
run repeatedly, in short sessions, that picks up exactly where the last
session left off. That means: on startup, load the most recent checkpoint
(not random weights); on exit (or periodically during the run), save the
current weights back to that same checkpoint path. This "always resume
from the last save, always save before stopping" pattern is what makes the
phrase "continuous self-improvement" in your original requirements
literally true — the agent never starts over, every session of play
(against the bot, itself, or you) is one more increment of training on top
of everything before it.

### 3. Assignment
- Finish `continuous_self_play(agent)` in `play.py`: load the latest
  self-play checkpoint, run `train_selfplay.py`'s episode loop (reusing
  that module's `play_selfplay_episode` function from Day 24 — don't
  duplicate code, import it) for a configurable number of episodes (e.g.
  `--episodes 500`), saving back to the same checkpoint path at the end.
- Finish `play_vs_human(agent)` by calling Day 27's
  `run_human_training_session`.
- Add a `--no_learn` flag to every mode that, when passed, skips any
  `update()` calls — useful for pure demos/evaluation without accidentally
  modifying your best checkpoint.
- Update `README.md` with a "How to run" section documenting all four
  modes and flags clearly — this is the first thing a recruiter or
  interviewer will read.

**Sanity Check:**
```bash
python play.py --mode self_play --episodes 200
python play.py --mode vs_bot --no_learn --checkpoint checkpoints/selfplay_latest.pt
python play.py --mode vs_human --checkpoint checkpoints/selfplay_latest.pt
```
```python
print("Day 28 OK -- all four play.py modes run without crashing and share one checkpoint lineage.")
```

**🔗 Further resources (optional, pick what helps):**
- No new external resources today — this is a good day to reread your own
  Days 20-27 code start to finish, which is itself a valuable study
  exercise: can you explain, out loud, what every function does and why,
  without looking anything up? That's the real test of whether the last 8
  days have stuck.

**✅ Concept Check:**
1. Why must `self_play` mode always load the latest checkpoint on startup
   and save back to it at the end, rather than starting fresh each time?
2. What's the purpose of a `--no_learn` flag across every mode?

<details><summary>Click to check your answers</summary>

1. So training is genuinely continuous across separate runs/sessions —
   this is what makes "continuous self-improvement" literally true: the
   agent never restarts from scratch, every session builds on the last.
2. It lets you run any mode purely for demonstration or evaluation without
   risk of accidentally overwriting your best saved checkpoint with an
   unwanted update.

</details>

---

## DAY 29 — Final Evaluation Suite, Portfolio Polish & v1.0 Release

### 1. Milestone & GitHub Deliverable
`training/final_evaluation.py` comparing every agent you've built across
the whole course in one table, a polished `README.md` with embedded charts
and a short written project narrative, and a tagged `v1.0` GitHub release.

```
git commit -m "Day 29: final evaluation suite + README polish + v1.0 release"
git tag -a v1.0 -m "Pong AI: from NumPy backprop to self-improving policy-gradient agent"
git push origin v1.0
```

### 2. Lesson

**📘 Lesson (read this first):**
The last lesson of the course is about *communicating* what you built,
which matters just as much as having built it. A portfolio reviewer will
spend maybe 90 seconds deciding whether to look closer — your `README.md`
needs to earn that attention fast. The strongest structure: (1) a one-line
pitch at the top ("A Pong-playing agent built from a hand-written NumPy
backprop engine, progressing through PyTorch imitation learning to a
self-improving REINFORCE policy-gradient agent with live human-adaptive
learning"), (2) a GIF or short clip of `watch` mode in action right under
that, (3) a results table comparing every agent you trained (Random, Day 4
→ NumPy behavior cloning, Day 15 → PyTorch behavior cloning, Day 18 →
REINFORCE vs. bot, Day 23 → self-play, Day 25) with win rates, (4) your
loss and win-rate charts embedded as images, (5) a short "what I learned"
section mentioning specific concepts (backpropagation via the chain rule,
gradient checking, policy gradients, variance reduction via baselines,
self-play stability, catastrophic forgetting) — these are exactly the
keywords a technical interviewer skims for. Tagging a `v1.0` release on
GitHub (`git tag` + push, see `GLOSSARY.md` §5) is a small, professional
touch that signals "this is a finished, intentional project," not an
abandoned side-experiment.

### 3. Assignment
- `training/final_evaluation.py`: for each of your saved checkpoints
  (random policy, NumPy-BC, PyTorch-BC, REINFORCE-vs-bot, self-play final),
  run 100 evaluation episodes against the bot (`evaluate=True`, no
  learning) and print/save a single comparison table (a plain
  `pandas.DataFrame` is a perfect fit here, given your pandas background).
- Record a short screen capture (any free screen recorder) of
  `python play.py --mode watch` and convert to GIF (e.g. with `ffmpeg` or
  any free online converter) to embed at the top of `README.md`.
- Write the final `README.md` following the 5-part structure from the
  lesson above.
- Commit everything, then tag and push a `v1.0` release.

**Sanity Check:**
```python
import pandas as pd
df = pd.DataFrame(results)  # columns: agent_name, win_rate
assert len(df) >= 5, "should have one row per major agent built across the course"
print(df)
print("Day 29 OK -- course complete. You built, trained, evaluated, and shipped")
print("a full ML+RL project: NumPy backprop -> PyTorch -> REINFORCE -> self-play")
print("-> live continuous learning. This is portfolio-ready.")
```

**🔗 Further resources (optional, pick what helps):**
- Browse a few highly-starred ML portfolio repos on GitHub (search "RL
  agent from scratch" or "pong reinforcement learning github") purely for
  `README.md` structure inspiration — not to copy code, just to see how
  other people present similar from-scratch projects.
- Search **"awesome README template"** for general structure/formatting
  ideas if you want to go further.

**✅ Concept Check:**
1. Why tag a `v1.0` release on GitHub instead of just leaving the last
   commit as-is?
2. What should the very top of your README answer in the first few
   seconds a reviewer looks at it?

<details><summary>Click to check your answers</summary>

1. It's a small, deliberate signal that this is a finished, intentional
   project rather than an abandoned side-experiment — a release tag reads
   as "I consider this done and stand behind it."
2. A one-line pitch of what the project actually is, plus a visual (GIF or
   chart) showing it working — a reviewer decides whether to keep reading
   within seconds, before they'd ever scroll down to your results table.

</details>

---

## Course Complete

Over roughly 110-115 hours across 29 days, you went from "I know Python and
pandas, ML is a black box" to having:

- **Days 1-10 — Foundations:** what ML and RL actually are; NumPy, linear
  algebra, calculus, and the chain rule, each taught *before* the day that
  needed it, with every formula verified numerically rather than just
  asserted.
- **Days 11-18 — Phase 1 (Supervised Learning):** hand-derived and
  gradient-checked backpropagation, built entirely in NumPy; mini-batches,
  train/test splits, and overfitting understood as concepts, not just
  code; a behavior-cloned Pong agent, first in NumPy, then rebuilt in
  PyTorch with a real understanding of what autograd and Adam are doing
  underneath the one-line API calls.
- **Days 19-29 — Phase 2 (Reinforcement Learning):** probability and
  stochastic sampling built by hand before PyTorch's `Categorical` ever
  hid it from you; REINFORCE policy gradients learned from reward alone;
  variance reduction via running baselines; stable self-play against
  frozen snapshots; and a final `play.py` that keeps learning live —
  against itself, the bot, or you — safely, without catastrophic
  forgetting.

Every piece of this is pushed to GitHub as a real, incrementally-committed
history, with `GLOSSARY.md` as your permanent notation reference and
`SYLLABUS.md` as the lecture notes + problem sets that built the whole
thing — exactly what a from-scratch ML/RL portfolio project should look
like.
