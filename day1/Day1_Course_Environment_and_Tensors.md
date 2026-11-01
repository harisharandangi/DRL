# Day 1 — Full Course: Environment & PyTorch Tensors
### Physical-AI / Robot-Learning Track · 6 hours

---

## What you'll achieve today

1. A Python + PyTorch environment that you never have to fight again.
2. A GitHub repo for the whole month, with your first commit.
3. Real fluency with **tensors** — the single data structure that every neural network, every robot policy, and every model you'll build this month is made of.

**End-of-day checkpoint:** your environment runs, your repo exists, and you can create, reshape, and compute with tensors and move them to a GPU — without copying code.

> Time map for today: **Part A setup (~1.5 hr) → Part B–E learning + code (~3 hr) → Practice set + commit (~1.5 hr).**

---

# PART A — Environment Setup (~1.5 hr)

You only do this once. Take your time and get it clean.

## A.1 Install Miniconda

Miniconda manages isolated Python environments so projects don't break each other.

- Download and install from: https://docs.conda.io/projects/miniconda/
- After installing, open a new terminal and verify:

```bash
conda --version
```

## A.2 Create your environment

```bash
conda create -n dl python=3.11 -y
conda activate dl
```

You should now see `(dl)` at the start of your terminal prompt. **Always activate this env** before working: `conda activate dl`.

## A.3 Install PyTorch and friends

PyTorch's install command depends on your hardware. Use the official selector to get the exact line for your system: https://pytorch.org/get-started/locally/

- **No NVIDIA GPU (CPU only):**
  ```bash
  pip install torch torchvision
  ```
- **NVIDIA GPU:** copy the CUDA-specific command from the selector page.

Then install the support libraries:

```bash
pip install numpy matplotlib jupyter
```

## A.4 Set up VS Code

- Install VS Code: https://code.visualstudio.com
- Add the **Python** and **Jupyter** extensions (Extensions panel → search → install).
- Open VS Code → Command Palette (`Ctrl/Cmd+Shift+P`) → "Python: Select Interpreter" → choose your `dl` conda env.

## A.5 Create your GitHub repo

- On https://github.com, create a new repository named e.g. `physical-ai-month1` (add a README so it isn't empty).
- Clone it locally:
  ```bash
  git clone https://github.com/<your-username>/physical-ai-month1.git
  cd physical-ai-month1
  mkdir day01_tensors
  ```

## A.6 Verify everything (and check GPU)

Create `day01_tensors/check.py`:

```python
import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count() if torch.cuda.is_available() else 0)
```

Run it:

```bash
python day01_tensors/check.py
```

If `CUDA available: False` and you have no NVIDIA GPU, that's fine — use **Google Colab** (https://colab.research.google.com) for heavy days (Days 5 and 7). In Colab: `Runtime → Change runtime type → GPU`, then run the same check.

✅ **Setup done.** Commit it:

```bash
git add .
git commit -m "Day 1: environment setup + GPU check"
git push
```

---

# PART B — What is a tensor, and why? (~20 min reading)

A **tensor** is just an n-dimensional array of numbers — the same idea as a NumPy array, with two superpowers added:

1. **It can live on a GPU**, so thousands of operations run in parallel.
2. **It can track gradients** (`autograd`), which is how networks learn. (You'll use this fully on Day 2.)

Mental model by number of dimensions:

| Dimensions | Name | Example |
|------------|------|---------|
| 0-D | scalar | a single loss value |
| 1-D | vector | a list of 10 sensor readings |
| 2-D | matrix | a batch of 32 images flattened into rows |
| 3-D | — | an RGB image: `(channels, height, width)` |
| 4-D | — | a batch of images: `(batch, channels, height, width)` |

Everything in deep learning — the data, the weights, the activations, the gradients — is a tensor. If you're fluent with tensors, the rest of the month is "just" arranging them correctly.

---

# PART C — Tensor Fundamentals with Code (~1.5 hr)

Work through every block below in a notebook (`day01_tensors/tensors.ipynb`). Type it; don't paste.

## C.1 Creating tensors

```python
import torch

# From Python data
a = torch.tensor([1, 2, 3])              # 1-D, int
b = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # 2-D, float

# Filled tensors
z = torch.zeros(2, 3)        # 2x3 of zeros
o = torch.ones(2, 3)         # 2x3 of ones
r = torch.rand(2, 3)         # uniform random in [0,1)
n = torch.randn(2, 3)        # standard normal (mean 0, std 1)
e = torch.eye(3)             # 3x3 identity matrix

# Ranges
ar = torch.arange(0, 10, 2)      # tensor([0, 2, 4, 6, 8])
ls = torch.linspace(0, 1, 5)     # 5 evenly spaced points 0..1

# "Like" another tensor's shape
zl = torch.zeros_like(b)         # zeros, same shape & dtype as b
```

## C.2 Tensor attributes

```python
print(b.shape)    # torch.Size([2, 2]) — the dimensions
print(b.dtype)    # torch.float32 — the number type
print(b.device)   # cpu (or cuda:0)
print(b.ndim)     # 2 — number of dimensions
print(b.numel())  # 4 — total number of elements
```

**Why it matters:** ~80% of beginner bugs are *shape mismatches* or *dtype mismatches*. Print `.shape` constantly.

## C.3 Indexing and slicing (just like NumPy)

```python
t = torch.arange(1, 13).reshape(3, 4)
# tensor([[ 1,  2,  3,  4],
#         [ 5,  6,  7,  8],
#         [ 9, 10, 11, 12]])

print(t[0])        # first row:   tensor([1, 2, 3, 4])
print(t[:, 1])     # second col:  tensor([2, 6, 10])
print(t[1, 2])     # single elem: tensor(7)
print(t[0:2, 0:2]) # top-left 2x2 block
print(t[t > 6])    # boolean mask: elements greater than 6
```

## C.4 Reshaping

```python
x = torch.arange(12)         # shape (12,)

x.reshape(3, 4)              # (3, 4)
x.reshape(2, -1)             # (2, 6)  — '-1' means "infer this dimension"
x.view(4, 3)                 # like reshape (requires contiguous memory)

m = torch.randn(1, 3, 1)
m.squeeze()                  # remove size-1 dims -> shape (3,)
m.unsqueeze(0)               # add a dim at position 0 -> (1, 1, 3, 1)

p = torch.randn(2, 3)
p.t()                        # transpose a 2-D tensor -> (3, 2)
img = torch.randn(3, 32, 32)
img.permute(1, 2, 0).shape   # reorder dims -> (32, 32, 3)
```

`unsqueeze` is constantly used to add a "batch" dimension before feeding a single sample to a model.

## C.5 Math operations

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([10.0, 20.0, 30.0])

a + b      # elementwise add -> [11, 22, 33]
a * b      # elementwise multiply -> [10, 40, 90]
a ** 2     # elementwise power -> [1, 4, 9]
torch.exp(a)   # e^a, elementwise

# Matrix multiplication (the core operation of neural nets)
M = torch.randn(2, 3)
N = torch.randn(3, 4)
M @ N            # shape (2, 4)
torch.matmul(M, N)  # same thing
```

> **Elementwise vs matrix multiply:** `*` multiplies position-by-position (shapes must match/broadcast). `@` is true matrix multiplication (inner dimensions must agree: `(2,3)@(3,4)` works, `(2,3)@(2,3)` does not).

## C.6 Aggregations (reductions)

```python
x = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])

x.sum()              # 21.0 — over all elements
x.mean()             # 3.5  (requires a float dtype!)
x.max()              # 6.0
x.sum(dim=0)         # sum down columns -> [5, 7, 9]
x.sum(dim=1)         # sum across rows  -> [6, 15]
x.argmax(dim=1)      # index of max in each row -> [2, 2]
x.mean(dim=0, keepdim=True)  # keep the reduced dim -> shape (1, 3)
```

`dim` is the axis you collapse. `argmax` is exactly how a classifier turns scores into a predicted label.

## C.7 The NumPy bridge

```python
import numpy as np

arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)   # SHARES memory with arr
back = t.numpy()            # back to NumPy, also shared

arr[0] = 99.0
print(t)  # tensor([99., 2., 3.]) — changed too, because memory is shared!

# To copy instead of share:
t_copy = torch.tensor(arr)  # independent copy
```

## C.8 Moving to the GPU

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

x = torch.randn(1000, 1000)
x = x.to(device)            # move to GPU (or stays on CPU)
y = x @ x                   # this now runs on the GPU if available
y = y.to("cpu")            # bring back to CPU (e.g. to convert to NumPy)
```

**Rule:** two tensors must be on the *same device* to operate together, or you'll get a runtime error.

## C.9 In-place operations & dtype conversion

```python
a = torch.ones(3)
a.add_(5)        # trailing underscore = modify in place -> [6, 6, 6]

i = torch.tensor([1, 2, 3])     # int64
f = i.float()                   # -> float32
back_to_int = f.long()          # -> int64
```

## C.10 A peek at autograd (full treatment on Day 2)

```python
w = torch.tensor(2.0, requires_grad=True)
y = w ** 2          # y = w^2
y.backward()        # compute dy/dw
print(w.grad)       # tensor(4.0)  because dy/dw = 2w = 4
```

This one line — `requires_grad=True` plus `.backward()` — is the entire engine of learning. Day 2 is devoted to it.

---

# PART D — Broadcasting (the concept that trips everyone up)

Broadcasting lets tensors of *different but compatible* shapes combine without you writing loops. PyTorch compares shapes from the **right**, and a dimension is compatible if it's equal or one of them is 1.

```python
a = torch.tensor([[1], [2], [3]])   # shape (3, 1)
b = torch.tensor([10, 20, 40, 80])  # shape (4,) -> treated as (1, 4)

a + b
# a stretches across columns, b stretches across rows -> result (3, 4):
# tensor([[11, 21, 41, 81],
#         [12, 22, 42, 82],
#         [13, 23, 43, 83]])
```

A practical use — normalizing each column of a data batch:

```python
data = torch.randn(100, 3)          # 100 samples, 3 features
mean = data.mean(dim=0)             # shape (3,)
std = data.std(dim=0)               # shape (3,)
normalized = (data - mean) / std    # (100,3) - (3,) broadcasts cleanly
```

**Habit:** before any `+`, `-`, `*`, predict the output shape in your head, then check with `.shape`.

---

# PART E — Worked Example: one linear layer by hand

This single example previews the whole of next week. A neural network layer computes `Y = X @ W + b`, then applies an activation. Let's do it with raw tensors.

```python
import torch

torch.manual_seed(0)  # reproducible random numbers

# 4 samples, each with 3 input features
X = torch.randn(4, 3)

# A linear layer mapping 3 features -> 2 outputs
W = torch.randn(3, 2)   # weight matrix
b = torch.randn(2)      # bias vector (broadcasts across the 4 samples)

# Forward pass
Z = X @ W + b           # shape: (4,3)@(3,2) -> (4,2), then +b broadcasts
print("Linear output shape:", Z.shape)   # (4, 2)

# ReLU activation: max(0, z), elementwise
A = torch.clamp(Z, min=0)   # or: torch.relu(Z)
print(A)
```

You just built the forward pass of a neural network layer using only the tensor operations from Part C. That's the whole idea — networks are matrix multiplies, broadcasts, and elementwise functions, stacked.

---

# PART F — Practice Set (do these in your notebook)

Try each before looking at the solutions. Predict shapes *before* running.

1. Create a 3×3 tensor of standard-normal random numbers and print its `shape`, `dtype`, and `device`.
2. Create a tensor of the even numbers from 0 to 18 using `arange`.
3. Reshape a length-12 tensor into shape `(3, 4)`, then into `(2, 6)`, then into `(2, -1)`. What does `-1` give?
4. Given a 4×4 tensor, extract: the second row, the last column, and the bottom-right 2×2 block.
5. Predict then verify the output shape of adding a `(3, 1)` tensor and a `(1, 5)` tensor.
6. Compute the matrix product of a `(2, 3)` and a `(3, 5)` tensor. What shape results, and why?
7. Normalize a `(5, 3)` tensor column-wise (subtract each column's mean, divide by its std).
8. For a 4×4 tensor, find the maximum value in each row and the index of that maximum (`argmax`).
9. Convert a NumPy array to a tensor with `from_numpy`, change the NumPy array, and show the tensor changed too. Then do it with `torch.tensor()` and show it did *not*.
10. Move a tensor to the GPU if available, square it, and move the result back to CPU.
11. Implement a linear layer forward pass for `X` of shape `(8, 4)`, `W` of shape `(4, 3)`, `b` of shape `(3,)`. Print the output shape.
12. Reimplement these NumPy operations in PyTorch: `np.dot(a, b)`, `np.sum(x, axis=0)`, `np.maximum(0, x)` (this is ReLU), and `np.reshape(x, (2, -1))`.
13. **Stretch:** Given an image-batch tensor of shape `(2, 3, 4, 4)` = `(batch, channels, H, W)`, compute the mean of each channel (a tensor of shape `(3,)`).

---

# PART G — Solutions

```python
import torch
import numpy as np

# 1
t = torch.randn(3, 3)
print(t.shape, t.dtype, t.device)

# 2
print(torch.arange(0, 19, 2))   # tensor([ 0,  2,  4,  6,  8, 10, 12, 14, 16, 18])

# 3
x = torch.arange(12)
print(x.reshape(3, 4))
print(x.reshape(2, 6))
print(x.reshape(2, -1).shape)   # (2, 6) — '-1' is inferred as 6

# 4
m = torch.arange(16).reshape(4, 4)
print(m[1])           # second row
print(m[:, -1])       # last column
print(m[2:, 2:])      # bottom-right 2x2

# 5
a = torch.zeros(3, 1)
b = torch.zeros(1, 5)
print((a + b).shape)  # (3, 5)

# 6
P = torch.randn(2, 3)
Q = torch.randn(3, 5)
print((P @ Q).shape)  # (2, 5) — inner dims (3) match and cancel

# 7
data = torch.randn(5, 3)
norm = (data - data.mean(dim=0)) / data.std(dim=0)
print(norm.mean(dim=0))  # ~0 for each column

# 8
g = torch.randn(4, 4)
print(g.max(dim=1).values)   # max per row
print(g.argmax(dim=1))       # index of max per row

# 9
arr = np.array([1.0, 2.0, 3.0])
shared = torch.from_numpy(arr)
arr[0] = 99.0
print(shared)                # tensor([99., 2., 3.]) -> shared memory
copied = torch.tensor(np.array([1.0, 2.0, 3.0]))
# (changing the original array now would NOT affect 'copied')

# 10
device = "cuda" if torch.cuda.is_available() else "cpu"
v = torch.randn(5).to(device)
result = (v ** 2).to("cpu")
print(result)

# 11
X = torch.randn(8, 4)
W = torch.randn(4, 3)
bias = torch.randn(3)
Y = X @ W + bias
print(Y.shape)              # (8, 3)

# 12
a = torch.tensor([1.0, 2.0, 3.0]); b = torch.tensor([4.0, 5.0, 6.0])
print(torch.dot(a, b))                       # np.dot
xx = torch.randn(3, 4)
print(xx.sum(dim=0))                         # np.sum(axis=0)
print(torch.clamp(xx, min=0))                # np.maximum(0, x) = ReLU
print(xx.reshape(2, -1))                     # np.reshape

# 13 (stretch)
imgs = torch.randn(2, 3, 4, 4)
print(imgs.mean(dim=(0, 2, 3)))   # mean over batch + height + width -> shape (3,)
```

---

# PART H — Today's Deliverable

Your `day01_tensors/` folder should contain:

- `check.py` — the environment/GPU check.
- `tensors.ipynb` — your worked-through Part C–E code.
- `practice.ipynb` (or appended cells) — your attempts at the Part F practice set.

Commit and push:

```bash
git add .
git commit -m "Day 1: tensors fundamentals + practice set"
git push
```

---

# PART I — Review & Log (last 30 min)

Write a short entry in your learning log answering:

- What is the difference between elementwise `*` and matrix `@`?
- What does broadcasting do, and what are the two compatibility rules?
- Why must two tensors be on the same device to operate together?
- What single line of code makes a tensor track gradients?

If you can answer those without looking, you've hit today's checkpoint.

---

# Common pitfalls (read these — they'll save you hours)

- **Shape errors** are the #1 bug. Print `.shape` before and after operations.
- **`mean()`/`std()` on integer tensors throw errors** — convert with `.float()` first.
- **Device mismatch** (`cpu` vs `cuda`) errors: keep everything on one `device`.
- **`from_numpy` shares memory** — if you don't want that, use `torch.tensor(...)`.
- **`view` vs `reshape`**: `view` needs contiguous memory; `reshape` is safer when unsure.

---

# What's next — Day 2

Tomorrow is **autograd** — the mechanism behind `requires_grad` and `.backward()` that you previewed in C.10. You'll do gradient descent by hand, build linear regression from scratch, then rebuild it with `nn.Module` and `torch.optim`. Today's tensor fluency is the foundation that makes all of it readable.

*Type the code, predict the shapes, commit every day. That's the whole method.*
