# Day 2 — Autograd & Backpropagation: The Heart of Everything

### Full course · ~6 hours · Physical-AI / Robot-Learning Track

> **Objective:** Understand backpropagation so deeply it stops feeling like magic. By tonight you can build a training loop from scratch and explain every line.

> **Why this day matters more than any other:** Every model you will ever train — image classifiers, reinforcement-learning policies, vision-language-action models — is trained by the *exact* loop you build today: compute an output, measure how wrong it is, compute the gradient of that error, and nudge the parameters downhill. Master this once and the rest of the month is variations on a theme.

---

## How today is structured

| Block | Time | Section |
|-------|------|---------|
| Learn | ~2 hr | Parts 1–4 (concepts) + the two videos |
| Build | ~3 hr | Parts 5–7 (the three coding exercises) |
| Review | ~1 hr | Part 8 (pitfalls) + Part 9 (practice) + commit & log |

Watch as you read: Karpathy's micrograd video (first ~1.5 hr) pairs perfectly with Parts 1–5; the 3Blue1Brown gradient-descent and backprop videos pair with Parts 1–3.

---

# PART 1 — The one idea: a derivative is a sensitivity

Forget the calculus-class definition for a moment. A derivative answers one practical question:

> *"If I nudge this input a tiny bit, how much — and in which direction — does the output change?"*

That number is the **gradient**. If the gradient of the loss with respect to a weight is `+5`, it means "increasing this weight increases the error," so to *reduce* error you move the weight in the **opposite** direction of the gradient. That single sentence is the whole of gradient descent:

```
new_parameter = old_parameter − learning_rate × gradient
```

- The **gradient** tells you the steepest uphill direction.
- The minus sign turns it into the steepest *downhill* direction.
- The **learning rate** controls step size.

Training a neural network = repeating this for millions of parameters at once. Backpropagation is just the efficient algorithm for computing all those gradients in one backward sweep.

---

# PART 2 — The computational graph

When you do math on PyTorch tensors that have `requires_grad=True`, PyTorch silently records every operation as a **graph**: nodes are tensors and operations, edges show how data flowed forward.

Consider `L = (a · b + a)²` with `a = 3`, `b = 4`. PyTorch sees it as a chain of small steps:

```
a ──┐
    ├─(×)──> c ──(+)──> d ──(²)──> L
b ──┘            ↑
a ───────────────┘
```

Step by step (the **forward pass**):

```
c = a * b   = 12
d = c + a   = 15
L = d ** 2  = 225
```

Each little operation (`×`, `+`, `²`) is simple and *knows its own local derivative*. Backprop strings these local derivatives together with the **chain rule** to get the gradient of `L` with respect to every input — without you ever doing the big messy derivative by hand.

---

# PART 3 — The chain rule, worked by hand

The chain rule says: to get the gradient of `L` w.r.t. some early variable, multiply the local derivatives along every path from that variable to `L`, and **sum over all paths**.

Let's compute `dL/da` and `dL/db` for the graph above, node by node, going **backward** from `L`:

**Local derivatives (each operation knows these):**
- `L = d²`  →  `dL/dd = 2d = 2(15) = 30`
- `d = c + a`  →  `dd/dc = 1`,  `dd/da = 1`
- `c = a · b`  →  `dc/da = b = 4`,  `dc/db = a = 3`

**Chain them backward:**

```
dL/dd = 30

dL/dc = dL/dd · dd/dc = 30 · 1 = 30
dL/db = dL/dc · dc/db = 30 · 3 = 90        # b only reaches L through c

dL/da has TWO paths to L:
   path through c:  dL/dc · dc/da = 30 · 4 = 120
   path through d:  dL/dd · dd/da = 30 · 1 = 30
   sum:             120 + 30        = 150
```

So **`dL/da = 150`** and **`dL/db = 90`**. We can check this against the closed form: `L = a²(b+1)²`, so `dL/da = 2a(b+1)² = 2·3·25 = 150` ✓ and `dL/db = a²·2(b+1) = 9·10 = 90` ✓.

That summing-over-paths step is exactly what `.backward()` automates. Now let's confirm it in code.

---

# PART 4 — Autograd mechanics in PyTorch

```python
import torch

a = torch.tensor(3.0, requires_grad=True)   # track gradients for a
b = torch.tensor(4.0, requires_grad=True)   # ...and for b

c = a * b        # PyTorch records: c was made by multiplying a and b
d = c + a
L = d ** 2

print(L)         # tensor(225., grad_fn=<PowBackward0>)

L.backward()     # walk the graph backward, fill in .grad on the leaves

print(a.grad)    # tensor(150.)   ← matches our hand calc
print(b.grad)    # tensor(90.)
```

The key pieces you must understand:

- **`requires_grad=True`** — marks a tensor as something whose gradient you want. These become the **leaves** of the graph (your parameters).
- **`grad_fn`** — every tensor *produced by an operation* carries a reference to the function that made it. That's how PyTorch knows the graph. Leaf tensors you created yourself have `grad_fn=None`.
- **`.backward()`** — must be called on a **scalar** (a single number, like a loss). It computes the gradient of that scalar w.r.t. every leaf with `requires_grad=True` and stores the result in each leaf's `.grad`.
- **`.grad`** — where the computed gradient lands. It is `None` until you call `.backward()`.

Two more you will use constantly:

```python
with torch.no_grad():
    # operations here are NOT recorded in the graph.
    # use this when updating parameters — the update step is not part of the model.
    ...

x.grad.zero_()   # reset a gradient to 0 (see Part 8 — gradients accumulate!)
```

Why must `.backward()` be on a scalar? Because "the gradient of a vector w.r.t. a vector" is a matrix (a Jacobian), which is ambiguous to store in `.grad`. A loss is always a single number, so this is never a problem in practice.

---

# PART 5 — BUILD 1: Gradient descent by hand on a scalar

Goal: *feel* `.backward()` and `.grad` driving a parameter to a minimum. We'll minimize `f(x) = (x − 3)²`, whose minimum is obviously at `x = 3`. The point is to reach it *only* using gradients.

```python
import torch

x = torch.tensor(0.0, requires_grad=True)   # start far from the answer
lr = 0.1                                     # learning rate (step size)

for step in range(50):
    y = (x - 3) ** 2          # forward: compute the value we want to minimize
    y.backward()              # backward: compute dy/dx, stored in x.grad

    with torch.no_grad():     # the update is bookkeeping, not part of the graph
        x -= lr * x.grad      # step downhill: x = x − lr·gradient

    x.grad.zero_()            # reset gradient before the next iteration

    if step % 10 == 0:
        print(f"step {step:2d}  x = {x.item():.4f}")

print(f"final x = {x.item():.4f}  (target 3.0000)")
```

**What you should see:** `x` climbs steadily from 0 toward 3 and stops there. The analytic gradient is `dy/dx = 2(x−3)`; at `x=0` that's `−6`, so `x` jumps up by `0.1·6 = 0.6` on the first step. Try it on paper for step 1, then check the printout matches.

**Experiments to run (5 min):**
- Set `lr = 0.5`. Faster? Set `lr = 1.1`. What happens, and why does it blow up? (Hint: the step overshoots the minimum each time.)
- Remove `x.grad.zero_()`. Watch the update get *bigger* every step. That bug is Part 8, pitfall #1 — see it now so you recognize it later.

---

# PART 6 — BUILD 2: Linear regression *from scratch*

Now the real thing: fit a line `y = w·x + b` to data, using nothing but tensors, `.backward()`, and a manual update. This is a neural network with one neuron and no activation — the simplest possible model, so all the focus stays on the training loop.

```python
import torch

torch.manual_seed(0)

# --- Data: a noisy line  y = 2x + 1 ------------------------------------
X = torch.linspace(-1, 1, 100).reshape(-1, 1)        # shape (100, 1)
y_true = 2 * X + 1 + 0.1 * torch.randn_like(X)        # true w=2, b=1, + noise

# --- Parameters we will learn (the leaves of the graph) ----------------
w = torch.randn(1, 1, requires_grad=True)             # random start
b = torch.zeros(1, requires_grad=True)

lr = 0.1

# --- Training loop -----------------------------------------------------
for epoch in range(200):
    # 1. FORWARD: predict, then measure error (mean squared error)
    y_pred = X @ w + b                                # (100,1) @ (1,1) -> (100,1)
    loss = ((y_pred - y_true) ** 2).mean()            # a single scalar

    # 2. BACKWARD: gradients of loss w.r.t. w and b
    loss.backward()

    # 3. UPDATE: step both parameters downhill
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    # 4. ZERO the gradients for the next iteration
    w.grad.zero_()
    b.grad.zero_()

    if epoch % 40 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}  "
              f"w {w.item():.3f}  b {b.item():.3f}")

print(f"\nLearned:  w = {w.item():.3f}  b = {b.item():.3f}   (true 2.0, 1.0)")
```

**What you should see:** loss falls toward ~0.01 (the noise floor), `w` approaches 2, `b` approaches 1. Memorize the four numbered steps — **forward → backward → update → zero** — because *every* training loop in deep learning is these four steps. Bigger models only change step 1 (the forward pass).

**Make sure you can answer:**
- Why is `loss` a single number and not a vector of 100 errors? (Because `.backward()` needs a scalar, and `.mean()` collapses the 100 squared errors into one.)
- What breaks if you delete the two `.grad.zero_()` lines? (Run it and watch.)
- What breaks if you remove `with torch.no_grad():`? (You'd be recording the *update* into the graph, which is wrong and will eventually error.)

---

# PART 7 — BUILD 3: The same model with `nn.Module` + `torch.optim`

You just did everything by hand. Now watch PyTorch's high-level tools do the *identical* work, so you understand exactly what they hide. This is the version you'll actually write from Day 3 onward.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

X = torch.linspace(-1, 1, 100).reshape(-1, 1)
y_true = 2 * X + 1 + 0.1 * torch.randn_like(X)

model = nn.Linear(1, 1)                                  # holds w and b for you
loss_fn = nn.MSELoss()                                   # the ((pred-true)**2).mean()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # knows how to update params

for epoch in range(200):
    y_pred = model(X)                # 1. forward
    loss = loss_fn(y_pred, y_true)   #    measure error

    optimizer.zero_grad()            # 4. zero (do it first, before backward)
    loss.backward()                  # 2. backward
    optimizer.step()                 # 3. update — replaces the manual w -= lr*w.grad

    if epoch % 40 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

print(f"\nLearned:  w = {model.weight.item():.3f}  "
      f"b = {model.bias.item():.3f}   (true 2.0, 1.0)")
```

**The exact mapping — this table is the whole point of today:**

| From scratch (Build 2) | High-level (Build 3) | What it does |
|---|---|---|
| `w`, `b` tensors with `requires_grad=True` | `nn.Linear(1, 1)` | Holds the learnable parameters |
| `X @ w + b` | `model(X)` | The forward pass |
| `((y_pred - y_true)**2).mean()` | `nn.MSELoss()` | Computes the scalar loss |
| `loss.backward()` | `loss.backward()` | Identical — autograd does the gradients |
| `w -= lr * w.grad` (under `no_grad`) | `optimizer.step()` | The parameter update |
| `w.grad.zero_(); b.grad.zero_()` | `optimizer.zero_grad()` | Reset gradients |

`nn` and `optim` are pure convenience. There is **no magic** — they wrap the loop you wrote by hand. When a future model misbehaves, you now have the mental model to debug it at this level.

---

# PART 8 — Pitfalls that will bite you (read carefully)

**1. Forgetting `zero_grad` → gradients accumulate.** PyTorch *adds* each new gradient to whatever is already in `.grad`. If you don't reset, your steps grow uncontrollably.

```python
x = torch.tensor(2.0, requires_grad=True)
(x**2).backward(); print(x.grad)   # tensor(4.)
(x**2).backward(); print(x.grad)   # tensor(8.)  ← added, not replaced!
```

This accumulation is intentional (it's useful for some advanced cases), which is why *you* must call `zero_grad()` every iteration.

**2. Updating parameters outside `torch.no_grad()`.** The update step is not part of your model. Recording it corrupts the graph and wastes memory; do every manual update inside `with torch.no_grad():`.

**3. Calling `.backward()` twice on the same graph.** PyTorch frees the graph after the first backward to save memory. A second call errors unless you used `loss.backward(retain_graph=True)`. In a normal loop you build a *fresh* graph each iteration, so this never comes up — but the error message will, if you accidentally reuse a loss.

**4. `.grad` is `None` on non-leaf tensors.** Only leaves (tensors you created with `requires_grad=True`) get a `.grad`. Intermediate results don't, by default. If you need an intermediate's gradient, call `.retain_grad()` on it before `backward()`.

**5. Mixing gradient-tracked tensors into logging/plotting.** To pull a plain number out for printing or plotting, use `.item()` (for scalars) or `.detach()` (for tensors). Never feed a graph-tracked tensor into NumPy/matplotlib directly.

**6. In-place operations on tensors needed for backward.** Operations like `x += 1` (in-place) can overwrite values autograd still needs, raising a runtime error. When in doubt, prefer `x = x + 1` inside the graph, and reserve in-place ops for the `no_grad` update step.

---

# PART 9 — Practice set

Do these in a notebook. Solutions follow each block — try first, then check.

### Exercise 1 — Gradient by hand, then verify
For `f(x) = x³ + 2x² − 5x`, compute `f'(x)` by hand, evaluate at `x = 2`, then confirm with autograd.

<details><summary>Solution</summary>

`f'(x) = 3x² + 4x − 5`; at `x=2`: `12 + 8 − 5 = 15`.
```python
x = torch.tensor(2.0, requires_grad=True)
(x**3 + 2*x**2 - 5*x).backward()
print(x.grad)   # tensor(15.)
```
</details>

### Exercise 2 — Two-variable chain rule by hand
For `a = 2.0`, `b = 5.0`, with `c = a*b`, `d = a + c`, `L = d²`, compute `dL/da` and `dL/db` on paper, then verify.

<details><summary>Solution</summary>

`L = (a + a·b)² = a²(1+b)²`. `dL/da = 2a(1+b)² = 2·2·36 = 144`. `dL/db = a²·2(1+b) = 4·12 = 48`.
```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(5.0, requires_grad=True)
c = a*b; d = a + c; L = d**2
L.backward()
print(a.grad, b.grad)   # tensor(144.) tensor(48.)
```
</details>

### Exercise 3 — Minimize a function with gradient descent
Use a loop to find the minimum of `f(x) = x² + 4x + 7` (analytic minimum at `x = −2`). Print `x` every 10 steps.

<details><summary>Solution</summary>

```python
x = torch.tensor(0.0, requires_grad=True)
for step in range(60):
    y = x**2 + 4*x + 7
    y.backward()
    with torch.no_grad():
        x -= 0.1 * x.grad
    x.grad.zero_()
print(x.item())   # ≈ -2.0
```
</details>

### Exercise 4 — Debug: why is `x.grad` `None`?
```python
x = torch.tensor(3.0)          # bug is on this line
y = x**2
y.backward()
print(x.grad)                  # prints None
```
Explain and fix.

<details><summary>Solution</summary>

`x` was created without `requires_grad=True`, so autograd never tracked it. Fix: `x = torch.tensor(3.0, requires_grad=True)`. Then `x.grad` is `tensor(6.)`.
</details>

### Exercise 5 — Fix the broken training loop
This loop's loss refuses to converge. Find the bug.
```python
for epoch in range(200):
    y_pred = X @ w + b
    loss = ((y_pred - y_true)**2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    # ??? something is missing
```

<details><summary>Solution</summary>

Missing `w.grad.zero_()` and `b.grad.zero_()`. Without them gradients accumulate across epochs and the updates spiral. Add both at the end of the loop.
</details>

### Exercise 6 — Two-feature linear regression
Extend Build 2 to inputs with **two** features. Generate `X` of shape `(100, 2)`, target `y = 3·x₁ − 2·x₂ + 1`, and learn a `w` of shape `(2, 1)` plus a scalar `b`. Confirm you recover `w ≈ [3, −2]`, `b ≈ 1`.

<details><summary>Solution sketch</summary>

```python
X = torch.randn(100, 2)
y_true = X @ torch.tensor([[3.0], [-2.0]]) + 1.0
w = torch.randn(2, 1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
for epoch in range(500):
    loss = ((X @ w + b - y_true)**2).mean()
    loss.backward()
    with torch.no_grad():
        w -= 0.1*w.grad; b -= 0.1*b.grad
    w.grad.zero_(); b.grad.zero_()
print(w.view(-1), b)   # ≈ [3, -2], 1
```
The training loop is **identical** to the 1-feature case — only the shapes changed. That is the lesson: scaling up a model rarely changes the loop.
</details>

### Exercise 7 — Watch accumulation, then think about why it's a feature
Run `.backward()` three times on `y = x**3` at `x = 2` *without* zeroing, printing `x.grad` each time. Explain the sequence.

<details><summary>Solution</summary>

`dy/dx = 3x² = 12`. You'll see `12, 24, 36` — each call adds 12. Accumulation lets you sum gradients over several mini-batches before one update (used in large-model training when a batch won't fit in memory), which is why PyTorch makes *you* decide when to reset.
</details>

---

# PART 10 — Review & checkpoint

**Before you close the laptop:**
- Commit both versions (Build 2 from scratch, Build 3 with `nn`/`optim`) to your repo.
- In your learning log, write the four-step loop **in your own words**: forward → loss → backward → step (and don't forget zero).

**You pass Day 2 if you can, without looking:**
- [ ] Explain why we move *against* the gradient.
- [ ] State what `requires_grad`, `.backward()`, and `.grad` each do.
- [ ] Write the from-scratch training loop from memory.
- [ ] Name, for each line of the `nn`/`optim` version, the hand-written line it replaces.
- [ ] Explain what goes wrong if you forget `zero_grad()` or `no_grad()`.

If any box is unchecked, redo the matching Build before moving on. Tomorrow (Day 3) you reuse this exact loop to train a real classifier on images — the only thing that changes is that the model gets bigger.

---

### Quick reference card

```python
x = torch.tensor(v, requires_grad=True)   # track gradients (a leaf / parameter)
y = f(x)                                   # forward pass builds the graph
loss = something_scalar(y)                 # must be a single number
loss.backward()                            # fills x.grad via the chain rule
with torch.no_grad():                      # don't record the update
    x -= lr * x.grad                       # gradient-descent step
x.grad.zero_()                             # reset before next iteration
```
