# Module 1 - Autodifferentiation

## Introduction

This lab builds the automatic differentiation system that powers neural network training. You will implement numerical derivatives, create a computation-tracking Scalar class, apply the chain rule, and build backpropagation using topological sort.

By the end, you will have a working autodiff system that computes gradients for arbitrary computations — the same core capability that makes PyTorch and TensorFlow possible.

![dia1](https://raw.githubusercontent.com/poridhiEng/lab-asset/63202daff5813e915ca065e58f5eba48ab948a50/AI-Engineering/Minitorch%20Labs/Module1/images/pp.drawio.svg)

**Prerequisites:** Completion of Module 0, basic calculus (derivatives, chain rule), Python classes and data structures.

## The Minitorch Journey: Module 1 of 5

![progress](https://raw.githubusercontent.com/poridhiEng/lab-asset/7402de8ed060736bbbe7dee41669b42c728992f9/AI-Engineering/Minitorch%20Labs/Module1/images/progress1.drawio.svg)

You are building **Minitorch**, a complete deep learning framework. In Module 0, you built:

- **Mathematical operators** (`mul`, `sigmoid`, `relu`) — the atomic computations
- **Gradient helpers** (`relu_back`, `log_back`) — the derivatives you will use here
- **Higher-order functions** (`map`, `reduce`, `zipWith`) — patterns for composing operations
- **Module system** (`Module`, `Parameter`) — organizing parameters hierarchically

| Module | Focus | Status |
|--------|-------|--------|
| **0** | Foundations | Completed |
| **1** (This Lab) | Autodifferentiation | In Progress |
| **2** | Tensors | Pending |
| **3** | Parallel Computing | Pending |
| **4** | Deep Learning | Pending |

This module connects your Module 0 work into a coherent autodiff system. The operators become forward methods that record computation history. The gradient helpers become backward methods that propagate gradients. The module system's `parameters()` method collects the variables that receive gradients during training.

---

## Learning Objectives

By the end of this lab, you will be able to:

1. Approximate derivatives numerically using central difference
2. Implement a Scalar class that tracks computation history
3. Apply the chain rule to compute gradients through composed functions
4. Build backpropagation using topological sort
5. Train a simple model using gradient descent

---

## Prologue: The Challenge

In Module 0, you built the atomic operations of a deep learning framework: `mul`, `sigmoid`, `relu`, and the module system for organizing parameters. You also implemented gradient helpers like `relu_back` and `log_back`. But a critical question remains: how do these pieces connect?

Consider training a simple model:

```python
# Forward pass
hidden = sigmoid(w1 * x + b1)
output = sigmoid(w2 * hidden + b2)
loss = (output - target) ** 2

# Backward pass - compute gradients for w1, b1, w2, b2
# ... how?
```

You could compute gradients by hand using calculus. For this 4-parameter model, that is tedious but feasible. For a model with millions of parameters, it is impossible. And even for small models, manual gradient computation is error-prone — a misplaced negative sign or forgotten chain rule application causes weeks of debugging.

This is the problem automatic differentiation solves. Every computation is a sequence of simple operations. If you know the derivative of each operation (the backward functions from Module 0), and you know how to combine derivatives (the chain rule), you can compute the gradient of any composition automatically.

When you call `loss.backward()` in PyTorch:
1. The forward pass records every operation in a computation graph
2. The backward pass traverses the graph in reverse
3. Each node applies its local gradient and propagates to its inputs
4. Gradients accumulate at the leaf variables (your parameters)

By the end of this lab, you will have built this entire system. The `relu_back` and `log_back` functions from Module 0 become the backward methods. The module system organizes the parameters that receive gradients. Everything connects.

## Environment Setup

Set up your environment:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip git
```

Clone your repository containing your Module 0 work:

```bash
git clone <your-repository-url> minitorch-module0
cd minitorch-module0
```

Replace `<your-repository-url>` with your GitHub/GitLab repository URL.

Set up the virtual environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Verify Module 0 is working:

```bash
pytest -v
```

All 43 Module 0 tests should pass (Tasks 0.1-0.4). The operators and module system from Module 0 are the foundation for this module.

Create the new files for Module 1:

```bash
touch minitorch/autodiff.py
touch minitorch/scalar.py
touch minitorch/scalar_functions.py
```

### Creating Tests Files

Create `tests/test_autodiff.py` with the following test content:

```python
"""Tests for autodiff module."""

import pytest
import math
from hypothesis import given
from hypothesis.strategies import floats


small_floats = floats(min_value=-100, max_value=100, allow_nan=False)


@pytest.mark.task1_1
def test_central_difference_square():
    """Test derivative of x^2."""
    from minitorch.autodiff import central_difference

    def square(x):
        return x * x

    # Derivative of x^2 is 2x
    assert abs(central_difference(square, 3.0) - 6.0) < 0.01
    assert abs(central_difference(square, 0.0) - 0.0) < 0.01
    assert abs(central_difference(square, -2.0) - (-4.0)) < 0.01


@pytest.mark.task1_1
def test_central_difference_mul():
    """Test partial derivatives of multiplication."""
    from minitorch.autodiff import central_difference

    def mul(x, y):
        return x * y

    # df/dx = y, df/dy = x
    assert abs(central_difference(mul, 3.0, 4.0, arg=0) - 4.0) < 0.01
    assert abs(central_difference(mul, 3.0, 4.0, arg=1) - 3.0) < 0.01


@pytest.mark.task1_1
@given(small_floats)
def test_central_difference_exp(x):
    """Test derivative of e^x."""
    from minitorch.autodiff import central_difference

    if math.isfinite(x) and abs(x) < 50:  # Avoid overflow
        def exp_fn(a):
            return math.exp(a)

        approx = central_difference(exp_fn, x)
        expected = math.exp(x)
        assert abs(approx - expected) < 0.01 * max(1, abs(expected))


@pytest.mark.task1_4
def test_topological_sort_simple():
    """Test topological sorting of computation graph."""
    from minitorch.scalar import Scalar
    from minitorch.autodiff import topological_sort

    a = Scalar(1.0)
    a.requires_grad_(True)
    b = Scalar(2.0)
    b.requires_grad_(True)
    c = a + b

    sorted_vars = topological_sort(c)
    # c should come before a and b in the sorted order
    assert c in sorted_vars
    assert a in sorted_vars or b in sorted_vars


@pytest.mark.task1_4
def test_backpropagate_simple():
    """Test backpropagation on simple computation."""
    from minitorch.scalar import Scalar
    from minitorch.autodiff import backpropagate

    a = Scalar(2.0)
    a.requires_grad_(True)
    b = Scalar(3.0)
    b.requires_grad_(True)

    c = a * b  # c = 6
    backpropagate(c, 1.0)

    # dc/da = b = 3, dc/db = a = 2
    assert abs(a.derivative - 3.0) < 0.01
    assert abs(b.derivative - 2.0) < 0.01
```

Create `tests/test_scalar.py` with the following test content:

```python
"""Tests for Scalar class and scalar functions."""

import pytest
import math
from hypothesis import given
from hypothesis.strategies import floats


small_floats = floats(min_value=-100, max_value=100, allow_nan=False)


@pytest.mark.task1_2
def test_scalar_creation():
    """Test basic Scalar creation."""
    from minitorch.scalar import Scalar

    s = Scalar(5.0)
    assert s.data == 5.0
    assert s.is_leaf()
    assert s.derivative is None


@pytest.mark.task1_3
def test_scalar_arithmetic():
    """Test Scalar arithmetic operations (requires ScalarFunctions)."""
    from minitorch.scalar import Scalar

    a = Scalar(2.0)
    b = Scalar(3.0)

    c = a + b
    assert c.data == 5.0

    d = a * b
    assert d.data == 6.0

    e = -a
    assert e.data == -2.0


@pytest.mark.task1_3
def test_scalar_requires_grad():
    """Test gradient tracking (requires ScalarFunctions)."""
    from minitorch.scalar import Scalar

    a = Scalar(2.0)
    a.requires_grad_(True)
    b = Scalar(3.0)
    b.requires_grad_(True)

    c = a * b
    assert not c.is_leaf()
    assert c.history is not None
    assert c.history.last_fn is not None


@pytest.mark.task1_3
def test_scalar_sigmoid():
    """Test sigmoid function."""
    from minitorch.scalar import Scalar

    a = Scalar(0.0)
    a.requires_grad_(True)
    b = a.sigmoid()

    assert abs(b.data - 0.5) < 0.01


@pytest.mark.task1_3
def test_scalar_relu():
    """Test ReLU function."""
    from minitorch.scalar import Scalar

    a = Scalar(-2.0)
    a.requires_grad_(True)
    b = a.relu()
    assert b.data == 0.0

    c = Scalar(3.0)
    c.requires_grad_(True)
    d = c.relu()
    assert d.data == 3.0


@pytest.mark.task1_3
@given(small_floats, small_floats)
def test_scalar_mul_backward(x, y):
    """Test multiplication backward pass."""
    from minitorch.scalar import Scalar
    from minitorch.autodiff import backpropagate

    if math.isfinite(x) and math.isfinite(y):
        a = Scalar(x)
        a.requires_grad_(True)
        b = Scalar(y)
        b.requires_grad_(True)

        c = a * b
        backpropagate(c, 1.0)

        # dc/da = b, dc/db = a
        assert a.derivative is not None
        assert b.derivative is not None
        assert abs(a.derivative - y) < 0.01
        assert abs(b.derivative - x) < 0.01
```

Update `tests/conftest.py` to add the Module 1 markers. Open the file and **append** these lines inside the existing `pytest_configure` function:

```python
def pytest_configure(config):
    # Module 0 markers (keep these existing lines)
    config.addinivalue_line("markers", "task0_1: Task 0.1 operators")
    config.addinivalue_line("markers", "task0_2: Task 0.2 property tests")
    config.addinivalue_line("markers", "task0_3: Task 0.3 functional")
    config.addinivalue_line("markers", "task0_4: Task 0.4 modules")
    # Module 1 markers
    config.addinivalue_line("markers", "task1_1: Task 1.1 numerical derivatives")
    config.addinivalue_line("markers", "task1_2: Task 1.2 scalar forward")
    config.addinivalue_line("markers", "task1_3: Task 1.3 chain rule")
    config.addinivalue_line("markers", "task1_4: Task 1.4 backpropagation")
    config.addinivalue_line("markers", "task1_5: Task 1.5 training")
```

> **Note**: After completing all chapters, update `minitorch/__init__.py` to export the new Module 1 components:
> ```python
> from .autodiff import central_difference, topological_sort, backpropagate
> from .scalar import Scalar
> ```
> This allows clean imports like `from minitorch import Scalar`. You will add these imports at the end of Chapter 5.

### Understanding the New Files

Module 1 adds three new implementation files and two test files:

**Project Structure After Module 1:**

```
minitorch-module0/
├── minitorch/
│   ├── __init__.py
│   ├── operators.py         # Module 0: Mathematical primitives
│   ├── module.py            # Module 0: Parameter management
│   ├── testing.py           # Module 0: Test utilities
│   ├── datasets.py          # Module 0: Dataset generators
│   ├── autodiff.py          # NEW: Core autodiff utilities
│   ├── scalar.py            # NEW: Scalar class with history tracking
│   └── scalar_functions.py  # NEW: Differentiable operations
├── tests/
│   ├── conftest.py          # Test configuration (updated)
│   ├── test_operators.py    # Module 0 tests
│   ├── test_module.py       # Module 0 tests
│   ├── test_autodiff.py     # NEW: Tests for numerical diff, backprop
│   └── test_scalar.py       # NEW: Tests for Scalar and functions
└── ...
```

**What Each New File Contains:**

| File | Purpose | Key Components |
|------|---------|----------------|
| `autodiff.py` | Core autodiff machinery | `central_difference`, `Variable`, `History`, `Context`, `topological_sort`, `backpropagate` |
| `scalar.py` | Computation-tracking values | `Scalar` class with history, `ScalarHistory`, arithmetic operations |
| `scalar_functions.py` | Differentiable operations | `Add`, `Mul`, `Neg`, `Inv`, `Log`, `Exp`, `Sigmoid`, `ReLU` with forward/backward methods |

**Connection to Module 0:**

The operators you implemented in Module 0 (`mul`, `sigmoid`, `relu`, etc.) define the mathematical behavior. The `*_back` functions you implemented (`relu_back`, `log_back`, etc.) define the gradients. Module 1 wraps these in a system that automatically applies the chain rule.

| Module 0 | Module 1 Equivalent | Role |
|----------|---------------------|------|
| `operators.mul(x, y)` | `Mul.forward(ctx, x, y)` | Computes x * y |
| (implicit) | `Mul.backward(ctx, d_out)` | Computes gradients |
| `operators.sigmoid(x)` | `Sigmoid.forward(ctx, x)` | Computes sigmoid |
| (implicit) | `Sigmoid.backward(ctx, d_out)` | Computes gradient |


## Chapter 1: Numerical Derivatives

### Progress Check

| Component | Status |
|-----------|--------|
| Numerical Derivatives | In Progress |
| Scalar Forward Pass | Pending |
| Chain Rule (Backward) | Pending |
| Backpropagation | Pending |
| Training | Pending |

Before building symbolic autodiff, you need a way to verify it works. Numerical differentiation provides ground truth for testing.

> **Why This Matters**: Autodiff computes exact symbolic derivatives. But how do you know the implementation is correct? Numerical derivatives give an independent approximation. If your autodiff gradient differs significantly from the numerical gradient, you have a bug. This "gradient checking" technique is how PyTorch's `torch.autograd.gradcheck` works — it compares analytical gradients against numerical approximations to catch bugs in custom operations.

### 1.1 What You Will Build

You will implement `central_difference` — a numerical method that approximates derivatives by evaluating a function at nearby points.

### 1.2 Think First: Derivative Approximation

**Question 1:** The forward difference approximates f'(x) as `(f(x+h) - f(x)) / h`. The central difference uses `(f(x+h) - f(x-h)) / (2h)`. Why is central difference more accurate?

<details>
<summary>Click to review</summary>

Central difference cancels out the first-order error term.

Using Taylor expansion:
- f(x+h) = f(x) + f'(x)h + f''(x)h²/2 + O(h³)
- f(x-h) = f(x) - f'(x)h + f''(x)h²/2 + O(h³)

Subtracting: f(x+h) - f(x-h) = 2f'(x)h + O(h³)

So central difference has error O(h²), while forward difference has error O(h).

</details>

**Question 2:** If h is too large, the approximation is inaccurate. If h is too small, floating-point errors dominate. What is a reasonable value for h?

<details>
<summary>Click to review</summary>

Typically h = 1e-5 to 1e-6 provides a good balance. This is small enough for accurate approximation but large enough to avoid floating-point cancellation errors.

</details>

**Question 3:** For a function f(x, y) = x * y, what is ∂f/∂x at (3, 4)?

<details>
<summary>Click to review</summary>

∂f/∂x = y = 4

The partial derivative with respect to x treats y as a constant. Since f = x * y, the derivative is just y.

</details>


![dia](https://raw.githubusercontent.com/poridhiEng/lab-asset/57f5a714eaa25cd262e42f0b075bfe11594eb713/AI-Engineering/Minitorch%20Labs/Module1/images/dia2.svg)

### 1.3 Implementation

Create `minitorch/autodiff.py`. Complete the blanks:

```python
"""
Automatic differentiation utilities for MiniTorch.
"""

from typing import Callable, List, Tuple, Any


def central_difference(f: Callable[..., float], *vals: float, arg: int = 0, epsilon: float = 1e-6) -> float:
    """
    Compute numerical derivative of f with respect to argument `arg`.

    Uses central difference: (f(x+h) - f(x-h)) / (2h)

    Args:
        f: Function to differentiate
        *vals: Input values to f
        arg: Which argument to differentiate with respect to (0-indexed)
        epsilon: Step size for numerical differentiation

    Returns:
        Approximate derivative

    Example:
        >>> def mul(x, y): return x * y
        >>> central_difference(mul, 3, 4, arg=0)  # df/dx at (3,4)
        4.0
        >>> central_difference(mul, 3, 4, arg=1)  # df/dy at (3,4)
        3.0
    """
    vals_list = list(vals)

    # Create vals with arg incremented by epsilon
    vals_plus = vals_list.copy()
    vals_plus[arg] = vals_plus[arg] + ___  # Q1: Add what?

    # Create vals with arg decremented by epsilon
    vals_minus = vals_list.copy()
    vals_minus[arg] = vals_minus[arg] - ___  # Q2: Subtract what?

    # Compute central difference
    f_plus = f(*vals_plus)
    f_minus = f(*vals_minus)

    return (f_plus - f_minus) / (2 * ___)  # Q3: Divide by what?
```

**Hints:**
- Q1-Q2: The step size variable
- Q3: The formula is (f(x+h) - f(x-h)) / (2h)

<details>
<summary>Click to see solution</summary>

```python
def central_difference(f: Callable[..., float], *vals: float, arg: int = 0, epsilon: float = 1e-6) -> float:
    vals_list = list(vals)

    vals_plus = vals_list.copy()
    vals_plus[arg] = vals_plus[arg] + epsilon

    vals_minus = vals_list.copy()
    vals_minus[arg] = vals_minus[arg] - epsilon

    f_plus = f(*vals_plus)
    f_minus = f(*vals_minus)

    return (f_plus - f_minus) / (2 * epsilon)
```

</details>

### 1.4 Understanding the Code

**Question:** Why use `vals_list.copy()` instead of modifying `vals_list` directly?

<details>
<summary>Click to review</summary>

Both `vals_plus` and `vals_minus` must remain independent. Modifying `vals_list` directly would cause the second modification to build on the first, producing incorrect values. Creating copies ensures each perturbation starts from the original values.

</details>

### 1.5 Verification by Central Difference
![dia](https://raw.githubusercontent.com/poridhiEng/lab-asset/63202daff5813e915ca065e58f5eba48ab948a50/AI-Engineering/Minitorch%20Labs/Module1/images/pp1.drawio.svg)

This image illustrates the Central Difference Method, a numerical technique used to approximate the derivative (slope) of a function $f(x)$ at a specific point $x$. Instead of measuring the slope at just one point, it calculates the slope of the secant line passing through two points equidistant from $x$ (specifically $x-\varepsilon$ and $x+\varepsilon$). The red line shows this approximation, while the "Approximation Error" is the gap between that line and the actual slope of the black curve at point $x$.

**Match the derivative to the function:**

| Function | Derivative (A-E) |
|----------|------------------|
| f(x) = x² | ___ |
| f(x) = 1/x | ___ |
| f(x) = log(x) | ___ |
| f(x) = e^x | ___ |
| f(x) = sin(x) | ___ |

**Options:**
- A: cos(x)
- B: e^x
- C: 2x
- D: 1/x
- E: -1/x²

<details>
<summary>Click to review answers</summary>

| Function | Derivative |
|----------|------------|
| f(x) = x² | C: 2x |
| f(x) = 1/x | E: -1/x² |
| f(x) = log(x) | D: 1/x |
| f(x) = e^x | B: e^x |
| f(x) = sin(x) | A: cos(x) |

You will implement backward methods for most of these in Chapter 3.

</details>

### 1.5 `minitorch/__init__.py`
```python
from .autodiff import central_difference
```

### 1.6 Test and Verify

**Predict:** What will these calls return?

```python
from minitorch.autodiff import central_difference

def square(x):
    return x * x

def mul(x, y):
    return x * y

print(central_difference(square, 3.0))           # Derivative of x² at x=3
print(central_difference(mul, 3.0, 4.0, arg=0))  # ∂(xy)/∂x at (3,4)
print(central_difference(mul, 3.0, 4.0, arg=1))  # ∂(xy)/∂y at (3,4)
```

<details>
<summary>Click to verify</summary>

![img1](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img5.png?raw=true)

Note: Results may have small floating-point errors like 5.999999999999872.

</details>

### 1.7 Checkpoint

Run the tests:

```bash
pytest tests/test_autodiff.py -v -k "task1_1"
```

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img1.png?raw=true)

**Self-Assessment:**
- [ ] Central difference returns correct derivatives for simple functions
- [ ] You can explain why central difference is more accurate than forward difference
- [ ] You understand the tradeoff in choosing epsilon

### 1.8 Experiment: Epsilon Sensitivity

Test how epsilon affects accuracy:

```python
import math
from minitorch.autodiff import central_difference

def exp_func(x):
    return math.exp(x)

# True derivative of e^x at x=1 is e^1 ≈ 2.718
true_derivative = math.e

for eps in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
    approx = central_difference(exp_func, 1.0, epsilon=eps)
    error = abs(approx - true_derivative)
    print(f"epsilon={eps:.0e}: approx={approx:.10f}, error={error:.2e}")
```

<details>
<summary>Click to see result</summary>

![img1](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img6.png?raw=true)

The error decreases as epsilon gets smaller, then increases again due to floating-point cancellation. The sweet spot is around 1e-6 to 1e-8.

</details>

### What's Next

You can now compute derivatives numerically. But numerical differentiation is slow (requires two function evaluations per derivative) and approximate. For a neural network with millions of parameters, computing numerical gradients would take hours. The next chapter builds symbolic autodiff that computes exact derivatives efficiently by tracking computations.


## Chapter 2: Scalar Forward Pass

### Progress Check

| Component | Status |
|-----------|--------|
| Numerical Derivatives | Completed |
| Scalar Forward Pass | In Progress |
| Chain Rule (Backward) | Pending |
| Backpropagation | Pending |
| Training | Pending |

Autodiff works by recording every operation during the forward pass. Each result knows what operation created it and what inputs were used. This computation graph enables gradient computation in the backward pass.

![dia](https://raw.githubusercontent.com/poridhiEng/lab-asset/7402de8ed060736bbbe7dee41669b42c728992f9/AI-Engineering/Minitorch%20Labs/Module1/images/pp2.drawio.svg)

> **Why This Matters**: Every time you write `z = x + y` in PyTorch with tensors that require gradients, PyTorch does not just compute z — it also records that z was created by adding x and y. This is the computation graph. When you call `z.backward()`, PyTorch traverses this graph in reverse. Without this recording, automatic differentiation would be impossible.

### 2.1 What You Will Build

You will implement:
- `Variable`: A node in the computation graph
- `Scalar`: A wrapper for float values that tracks computation history
- `ScalarFunction`: Base class for differentiable operations

### 2.2 Think First: Computation Graphs

Consider this computation:

```python
a = Scalar(2.0)
b = Scalar(3.0)
c = a * b      # c = 6.0
d = c + 1.0    # d = 7.0
```

**Question 1:** Draw the computation graph. What are the nodes and edges?

<details>
<summary>Click to review</summary>

![dia3](https://raw.githubusercontent.com/poridhiEng/lab-asset/57f5a714eaa25cd262e42f0b075bfe11594eb713/AI-Engineering/Minitorch%20Labs/Module1/images/dia3.svg)

Nodes are values (a, b, c, d, and the constant 1.0). Edges represent operations that created each value.

</details>

**Question 2:** To compute ∂d/∂a, what information does d need to store?

<details>
<summary>Click to review</summary>

d needs to know:
1. That it was created by `add`
2. Its inputs were c and 1.0
3. c needs the same information (created by `mul`, inputs a and b)

Each node stores its operation and inputs. This creates a linked structure that can be traversed backward.

</details>

### 2.3 Implementation

First, create the Variable base class in `minitorch/autodiff.py`:

```python
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass
class Variable:
    """
    A node in the computation graph.

    Attributes:
        history: Record of the operation that created this variable
        derivative: Accumulated gradient (set during backward pass)
        name: Optional name for debugging
    """
    history: Optional["History"] = None
    derivative: Optional[float] = None
    name: Optional[str] = None

    def is_leaf(self) -> bool:
        """A leaf variable has no history (was not created by an operation)."""
        return self.history is None

    def is_constant(self) -> bool:
        """A constant has no history and will not receive gradients."""
        return self.history is None

    def requires_grad_(self, requires_grad: bool = True) -> "Variable":
        """Set whether this variable should track gradients."""
        if requires_grad:
            self.history = History()
        else:
            self.history = None
        return self


@dataclass
class History:
    """
    Records the operation that created a variable.

    Attributes:
        last_fn: The function class that created this variable
        ctx: Context object storing values needed for backward
        inputs: The input variables to the operation
    """
    last_fn: Optional[type] = None
    ctx: Optional["Context"] = None
    inputs: Sequence["Variable"] = ()
```

Now create `minitorch/scalar.py`. Complete the blanks:

```python
"""
Scalar class for autodifferentiation on single values.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Type, Union

from .autodiff import Variable, History


@dataclass
class ScalarHistory:
    """
    Records the operation that created a Scalar.
    """
    last_fn: Optional[Type["ScalarFunction"]] = None
    ctx: Optional[Context] = None
    inputs: Sequence["Scalar"] = ()


class Scalar(Variable):
    """
    A scalar value that tracks computation history for autodiff.

    Attributes:
        data: The actual float value
        history: Record of how this scalar was computed
        derivative: Gradient accumulated during backward pass
    """

    def __init__(self, data: float, history: Optional[ScalarHistory] = None, name: Optional[str] = None):
        super().__init__()
        self.data = data
        self.history = history
        self.name = name
        self.derivative = None

    def __repr__(self) -> str:
        return f"Scalar({self.data})"

    def __float__(self) -> float:
        return float(self.data)

    # Comparison operators (for convenience, not differentiable)
    def __lt__(self, other: Union[Scalar, float]) -> bool:
        other_val = other.data if isinstance(other, Scalar) else other
        return self.data < other_val

    def __gt__(self, other: Union[Scalar, float]) -> bool:
        other_val = other.data if isinstance(other, Scalar) else other
        return self.data > other_val

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Scalar):
            return self.data == other.data
        return self.data == other

    # Leaf detection
    def is_leaf(self) -> bool:
        """Leaf scalars have no computation history."""
        return self.history is None or self.history.last_fn is None

    def requires_grad_(self, requires_grad: bool = True) -> Scalar:
        """Enable or disable gradient tracking."""
        if requires_grad:
            if self.history is None:
                self.history = ScalarHistory()
        else:
            self.history = None
        return self

    # Accumulate gradients
    def accumulate_derivative(self, deriv: float) -> None:
        """Add to the accumulated derivative."""
        if self.derivative is None:
            self.derivative = ___  # Q1: Initialize to what?
        else:
            self.derivative = self.derivative + ___  # Q2: Add what?

    def zero_grad_(self) -> None:
        """Reset gradient to None."""
        self.derivative = None

    # Arithmetic operations - delegate to ScalarFunction
    # NOTE: These methods reference Add, Mul, Neg, etc. from scalar_functions.py
    # They will not work until you complete Chapter 3. The import is added at
    # the end of this file to avoid circular imports.
    def __add__(self, other: Union[Scalar, float]) -> Scalar:
        return Add.apply(self, other)

    def __radd__(self, other: Union[Scalar, float]) -> Scalar:
        return Add.apply(other, self)

    def __mul__(self, other: Union[Scalar, float]) -> Scalar:
        return Mul.apply(self, other)

    def __rmul__(self, other: Union[Scalar, float]) -> Scalar:
        return Mul.apply(other, self)

    def __neg__(self) -> Scalar:
        return Neg.apply(self)

    def __sub__(self, other: Union[Scalar, float]) -> Scalar:
        return Add.apply(self, Neg.apply(other))

    def __rsub__(self, other: Union[Scalar, float]) -> Scalar:
        return Add.apply(other, Neg.apply(self))

    def __truediv__(self, other: Union[Scalar, float]) -> Scalar:
        return Mul.apply(self, Inv.apply(other))

    def __rtruediv__(self, other: Union[Scalar, float]) -> Scalar:
        return Mul.apply(other, Inv.apply(self))

    def log(self) -> Scalar:
        return Log.apply(self)

    def exp(self) -> Scalar:
        return Exp.apply(self)

    def sigmoid(self) -> Scalar:
        return Sigmoid.apply(self)

    def relu(self) -> Scalar:
        return ReLU.apply(self)


class Context:
    """
    Storage for values needed during the backward pass.
    """
    def __init__(self):
        self._saved_values: Tuple[float, ...] = ()

    def save_for_backward(self, *values: float) -> None:
        """Store values needed for computing gradients."""
        self._saved_values = values

    @property
    def saved_values(self) -> Tuple[float, ...]:
        return self._saved_values
```

> **Note**: The arithmetic methods (`__add__`, `__mul__`, etc.) reference `Add`, `Mul`, and other classes from `scalar_functions.py`. These methods will raise `NameError` until you complete Chapter 3 and add the required import at the end of this file.

**Hints:**
- Q1: The first gradient contribution
- Q2: Add the new derivative contribution

<details>
<summary>Click to see solution</summary>

```python
def accumulate_derivative(self, deriv: float) -> None:
    if self.derivative is None:
        self.derivative = deriv
    else:
        self.derivative = self.derivative + deriv
```

</details>

### 2.4 Understanding the Code

Match each component to its purpose:

| Component | Purpose (A-D) |
|-----------|---------------|
| `Scalar.data` | ___ |
| `Scalar.history` | ___ |
| `Scalar.derivative` | ___ |
| `Context` | ___ |

**Options:**
- A: Stores the actual float value
- B: Records how this value was computed
- C: Accumulates gradient during backward pass
- D: Saves values from forward pass for backward pass

<details>
<summary>Click to review answers</summary>

| Component | Purpose |
|-----------|---------|
| `Scalar.data` | A: Stores the actual float value |
| `Scalar.history` | B: Records how this value was computed |
| `Scalar.derivative` | C: Accumulates gradient during backward pass |
| `Context` | D: Saves values from forward pass for backward pass |

</details>

Update the `minitorch/__init__.py` file
```python
from .autodiff import central_difference
from .scalar import Scalar
```

### 2.5 Test and Verify

**Predict:** What does this code print?

```python
from minitorch.scalar import Scalar

a = Scalar(2.0, name="a")
b = Scalar(3.0, name="b")

print(f"a.data = {a.data}")
print(f"a.is_leaf() = {a.is_leaf()}")
print(f"a.derivative = {a.derivative}")

a.accumulate_derivative(1.0)
a.accumulate_derivative(2.0)
print(f"After accumulating: a.derivative = {a.derivative}")
```

<details>
<summary>Click to verify</summary>

![img3](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img8.png?raw=true)


The derivative starts as None, then accumulates 1.0 + 2.0 = 3.0.

</details>

### 2.6 Checkpoint

**Self-Assessment:**
- [ ] Scalar stores both data and history
- [ ] `is_leaf()` correctly identifies scalars without history
- [ ] `accumulate_derivative` adds to existing gradient
- [ ] You understand why Context stores values for backward

### What's Next

You have Scalars that can track their history. But the history is empty — operations do not record themselves yet. The next chapter implements ScalarFunction, which performs operations AND records them in the history. This is where the forward pass actually builds the computation graph.


## Chapter 3: Scalar Functions and the Chain Rule

### Progress Check

| Component | Status |
|-----------|--------|
| Numerical Derivatives | Completed |
| Scalar Forward Pass | Completed |
| Chain Rule (Backward) | In Progress |
| Backpropagation | Pending |
| Training | Pending |

Each operation needs two methods: `forward` (compute the result) and `backward` (compute the gradient). The chain rule connects them.

> **Why This Matters**: The chain rule is the mathematical foundation of backpropagation. If z = f(g(x)), then dz/dx = (dz/df) * (df/dx). Autodiff applies this recursively through the entire computation graph. Every layer in a neural network is a composed function. Understanding the chain rule transforms backpropagation from magic to mechanism — and enables you to implement custom operations correctly.

### 3.1 What You Will Build

You will implement `ScalarFunction` with:
- `forward`: Compute result and save values for backward
- `backward`: Compute gradients using saved values
- `apply`: Class method that runs forward and records history

### 3.2 Think First: The Chain Rule

**Question 1:** If y = sigmoid(x) and you have dy (the gradient of the loss with respect to y), what is dx?

<details>
<summary>Click to review</summary>

By the chain rule: dx = dy * (d sigmoid / dx)

The derivative of sigmoid(x) is sigmoid(x) * (1 - sigmoid(x)).

So: dx = dy * sigmoid(x) * (1 - sigmoid(x))

This is why the output of sigmoid must be saved during forward — it is needed for backward.

</details>

**Question 2:** For z = x * y, given dz, what are dx and dy?

<details>
<summary>Click to review</summary>

The partial derivatives are:
- ∂z/∂x = y
- ∂z/∂y = x

By the chain rule:
- dx = dz * y
- dy = dz * x

This is why multiplication's backward needs to save both inputs.

</details>

**Question 3:** For w = a + b + c, given dw, what are da, db, dc?

<details>
<summary>Click to review</summary>

Addition has derivative 1 with respect to each input:
- da = dw * 1 = dw
- db = dw * 1 = dw
- dc = dw * 1 = dw

The same gradient flows to all inputs of addition.

</details>

### 3.3 Implementation

Create `minitorch/scalar_functions.py`. Complete the blanks:

```python
"""
Scalar functions with forward and backward methods.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Tuple, Union

if TYPE_CHECKING:
    from .scalar import Scalar, Context

import math


class ScalarFunction:
    """
    Base class for differentiable scalar operations.

    Subclasses must implement:
        forward: Compute result from inputs
        backward: Compute gradient with respect to inputs
    """

    @classmethod
    def apply(cls, *raw_vals: Union[Scalar, float]) -> Scalar:
        """
        Apply the function and record history for autodiff.
        """
        from .scalar import Scalar, ScalarHistory, Context

        # Convert floats to Scalars
        scalars = []
        for val in raw_vals:
            if isinstance(val, Scalar):
                scalars.append(val)
            else:
                # Wrap float as a Scalar (no gradient tracking)
                scalars.append(Scalar(float(val)))

        # Extract raw float values for forward
        raw_data = [s.data for s in scalars]

        # Create context to save values for backward
        ctx = Context()

        # Call forward - subclass implements this
        result_data = cls.forward(ctx, *raw_data)

        # Check if any input requires gradient
        requires_grad = any(
            s.history is not None for s in scalars
        )

        # Create result Scalar
        if requires_grad:
            history = ScalarHistory(
                last_fn=___,     # Q1: What function created this?
                ctx=___,         # Q2: What context to pass?
                inputs=scalars
            )
        else:
            history = None

        return Scalar(result_data, history=history)

    @staticmethod
    def forward(ctx: Context, *inputs: float) -> float:
        """Compute the function output. Override in subclass."""
        raise NotImplementedError()

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float, ...]:
        """
        Compute gradients with respect to inputs.

        Args:
            ctx: Context with saved values from forward
            d_output: Gradient of loss with respect to output

        Returns:
            Tuple of gradients, one per input
        """
        raise NotImplementedError()


# ============== Implemented Functions ==============

class Add(ScalarFunction):
    """Addition: z = x + y"""

    @staticmethod
    def forward(ctx: Context, x: float, y: float) -> float:
        return x + y

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float, float]:
        # d(x+y)/dx = 1, d(x+y)/dy = 1
        return d_output, d_output


class Mul(ScalarFunction):
    """Multiplication: z = x * y"""

    @staticmethod
    def forward(ctx: Context, x: float, y: float) -> float:
        ctx.save_for_backward(___, ___)  # Q3: Save what?
        return x * y

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float, float]:
        x, y = ctx.saved_values
        # d(xy)/dx = y, d(xy)/dy = x
        return d_output * ___, d_output * ___  # Q4: Multiply by what?


class Neg(ScalarFunction):
    """Negation: z = -x"""

    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        return -x

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        # d(-x)/dx = -1
        return (-d_output,)


class Inv(ScalarFunction):
    """Inverse: z = 1/x"""

    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        ctx.save_for_backward(x)
        return 1.0 / x

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        (x,) = ctx.saved_values
        # d(1/x)/dx = -1/x^2
        return (-d_output / (x * x),)


class Log(ScalarFunction):
    """Natural log: z = log(x)"""

    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        ctx.save_for_backward(___)  # Q5: Save what?
        return math.log(x)

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        (x,) = ctx.saved_values
        # d(log(x))/dx = 1/x
        return (d_output / ___,)  # Q6: Divide by what?


class Exp(ScalarFunction):
    """Exponential: z = e^x"""

    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        result = math.exp(x)
        ctx.save_for_backward(result)  # Save output, not input!
        return result

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        (result,) = ctx.saved_values
        # d(e^x)/dx = e^x = result
        return (d_output * result,)


class Sigmoid(ScalarFunction):
    """Sigmoid: z = 1 / (1 + e^(-x))"""

    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        if x >= 0:
            result = 1.0 / (1.0 + math.exp(-x))
        else:
            exp_x = math.exp(x)
            result = exp_x / (1.0 + exp_x)
        ctx.save_for_backward(___)  # Q7: Save what?
        return result

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        (result,) = ctx.saved_values
        # d(sigmoid)/dx = sigmoid * (1 - sigmoid)
        return (d_output * result * (1.0 - ___),)  # Q8: 1 minus what?


class ReLU(ScalarFunction):
    """ReLU: z = max(0, x)"""

    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        ctx.save_for_backward(x)
        return max(0.0, x)

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        (x,) = ctx.saved_values
        # d(relu)/dx = 1 if x > 0 else 0
        return (d_output if ___ else 0.0,)  # Q9: What condition?
```

**Hints:**
- Q1-Q2: The function class itself and the context object
- Q3-Q4: For mul, backward needs both inputs to compute gradients
- Q5-Q6: For log, backward needs x to compute 1/x
- Q7-Q8: For sigmoid, backward uses the output (result)
- Q9: ReLU has gradient 1 when input was positive

<details>
<summary>Click to see solution</summary>

```python
# In apply:
history = ScalarHistory(
    last_fn=cls,
    ctx=ctx,
    inputs=scalars
)

# Mul:
@staticmethod
def forward(ctx: Context, x: float, y: float) -> float:
    ctx.save_for_backward(x, y)
    return x * y

@staticmethod
def backward(ctx: Context, d_output: float) -> Tuple[float, float]:
    x, y = ctx.saved_values
    return d_output * y, d_output * x

# Log:
@staticmethod
def forward(ctx: Context, x: float) -> float:
    ctx.save_for_backward(x)
    return math.log(x)

@staticmethod
def backward(ctx: Context, d_output: float) -> Tuple[float]:
    (x,) = ctx.saved_values
    return (d_output / x,)

# Sigmoid:
class Sigmoid(ScalarFunction):
    """Sigmoid: z = 1 / (1 + e^(-x))"""

    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        if x >= 0:
            result = 1.0 / (1.0 + math.exp(-x))
        else:
            exp_x = math.exp(x)
            result = exp_x / (1.0 + exp_x)

        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        (result,) = ctx.saved_values
        return (d_output * result * (1.0 - result),)

# ReLU:
@staticmethod
def backward(ctx: Context, d_output: float) -> Tuple[float]:
    (x,) = ctx.saved_values
    return (d_output if x > 0 else 0.0,)
```

</details>

### 3.4 Understanding the Code

**Question:** Why does Exp save the output (`result`) instead of the input (`x`) for backward?

<details>
<summary>Click to review</summary>

The derivative of e^x is e^x. The backward pass needs e^x. Since e^x was already computed in the forward pass, saving the result avoids recomputing it. This is a common optimization — save what is needed, whether input or output.

</details>

### 3.5 Update the `minitorch/scalar.py` file
Now that `scalar_functions.py` is complete, add this import at the **end** of `minitorch/scalar.py` to enable the arithmetic operations:

```python
# Import at end of file to avoid circular import
from .scalar_functions import Add, Mul, Neg, Inv, Log, Exp, Sigmoid, ReLU
```
This connects the Scalar methods (`__add__`, `__mul__`, etc.) to the ScalarFunction classes you just implemented.

### 3.6 Update `minitorch/autodiff.py`
At the very end of the file add
```python
def backpropagate(final_var: Variable, deriv: float = 1.0) -> None:
    """
    Run reverse-mode autodiff starting from final_var.
    """

    stack = [(final_var, deriv)]

    while stack:
        var, d = stack.pop()

        # accumulate gradient
        if hasattr(var, "accumulate_derivative"):
            var.accumulate_derivative(d)

        # stop if leaf
        if var.history is None or var.history.last_fn is None:
            continue

        h = var.history

        grads = h.last_fn.backward(h.ctx, d)

        for inp, g in zip(h.inputs, grads):
            stack.append((inp, g))
```

### 3.7 Test and Verify

**Predict:** What does this computation produce?

```python
from minitorch.scalar import Scalar

a = Scalar(2.0)
a.requires_grad_(True)
b = Scalar(3.0)
b.requires_grad_(True)

c = a * b  # c = 6.0

print(f"c.data = {c.data}")
print(f"c.is_leaf() = {c.is_leaf()}")
print(f"c.history.last_fn = {c.history.last_fn}")
```

<details>
<summary>Click to verify</summary>

```
c.data = 6.0
c.is_leaf() = False
c.history.last_fn = <class 'minitorch.scalar_functions.Mul'>
```

c is not a leaf because it was created by Mul. Its history records this.

</details>

### 3.8 Checkpoint

Run the tests:

```bash
pytest tests/test_scalar.py -v -k "task1_2 or task1_3"
```

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img2.png?raw=true)

**Self-Assessment:**
- [ ] Forward computes correct results
- [ ] Context saves necessary values
- [ ] Backward uses chain rule correctly
- [ ] You can derive the backward formula for a new operation

### 3.9 Experiment: Custom Operation

Implement the square operation (z = x²):

```python
class Square(ScalarFunction):
    """Square: z = x^2"""

    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        # What should you save?
        # What should you return?
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        # Derivative of x^2 is 2x
        pass
```

<details>
<summary>Click to see solution</summary>

```python
class Square(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, x: float) -> float:
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float]:
        (x,) = ctx.saved_values
        return (d_output * 2 * x,)
```

</details>


**Verify the connection works:**

```bash
python -c "from minitorch.scalar import Scalar; a = Scalar(2.0); b = Scalar(3.0); print((a + b).data)"
```

Expected output: `5.0`

### What's Next

Each ScalarFunction knows how to compute its own local gradient. But computing the gradient for a complex expression requires visiting every operation in the right order and combining local gradients using the chain rule. The next chapter implements backpropagation using topological sort — the algorithm that makes `loss.backward()` work.

## Chapter 4: Backpropagation

### Progress Check

| Component | Status |
|-----------|--------|
| Numerical Derivatives | Completed |
| Scalar Forward Pass | Completed |
| Chain Rule (Backward) | Completed |
| Backpropagation | In Progress |
| Training | Pending |

Backpropagation traverses the computation graph in reverse order, computing gradients using the chain rule. The order matters — a node's gradient depends on all nodes that use it.

> **Why This Matters**: When you call `loss.backward()` in PyTorch, this is exactly what happens. The framework uses topological sort to order operations, then processes them in reverse order, accumulating gradients at each step. Understanding this process demystifies training, enables debugging gradient issues (like vanishing or exploding gradients), and prepares you for implementing custom autograd functions.

### 4.1 What You Will Build

You will implement:
- `topological_sort`: Order nodes so children come before parents
- `backpropagate`: Traverse in reverse order, computing gradients

### 4.2 Think First: Traversal Order

Consider this computation graph:

![dia6](https://raw.githubusercontent.com/poridhiEng/lab-asset/7402de8ed060736bbbe7dee41669b42c728992f9/AI-Engineering/Minitorch%20Labs/Module1/images/pp5.drawio.svg)

**Question 1:** In what order should nodes be processed during backward pass?

<details>
<summary>Click to review</summary>

Reverse topological order is required: f, e, d, c, b, a (or f, d, e, c, a, b)

The key is: a node must be processed AFTER all nodes that depend on it. Since f depends on d and e, f is processed first. Since d and e depend on c, c is processed after them.

</details>

**Question 2:** Variable c is used twice (by both d and e). How does this affect gradient computation?

<details>
<summary>Click to review</summary>

Gradients accumulate. When d is processed, ∂d/∂c is computed and contributed to c's gradient. When e is processed, ∂e/∂c is computed and ADDED to c's gradient. The total gradient of c is the sum of all paths from f to c.

This is why `accumulate_derivative` is used instead of just setting the derivative.

</details>

### 4.3 Implementation

Add to `minitorch/autodiff.py`. Complete the blanks:

```python
from typing import List, Set


def topological_sort(variable: Variable) -> List[Variable]:
    """
    Return variables in topological order (children before parents).

    For backpropagation, a variable must be processed AFTER all
    variables that depend on it have been processed.

    Args:
        variable: The output variable (e.g., loss)

    Returns:
        List of variables in topological order
    """
    order: List[Variable] = []
    visited: Set[int] = set()

    def visit(var: Variable) -> None:
        # Use id() to handle variables that might compare equal
        var_id = id(var)

        if var_id in visited:
            return
        visited.add(var_id)

        # Visit children first (variables this one depends on)
        if var.history is not None and var.history.inputs:
            for input_var in var.history.___:  # Q1: Access what?
                visit(input_var)

        # Add this variable AFTER its children
        order.append(___)  # Q2: Append what?

    visit(variable)
    return order


def backpropagate(variable: Variable, deriv: float = 1.0) -> None:
    """
    Run backpropagation starting from variable.

    Computes gradients for all leaf variables in the computation graph.

    Args:
        variable: Output variable to differentiate (e.g., loss)
        deriv: Gradient of variable (default 1.0 for scalar loss)
    """
    # Get variables in topological order
    sorted_vars = topological_sort(variable)

    # Process in REVERSE topological order (output first)
    sorted_vars = list(reversed(___))  # Q3: Reverse what?

    # Initialize gradient of output
    variable.derivative = deriv

    for var in sorted_vars:
        if var.is_leaf():
            # Leaf variables just accumulate gradients, nothing to propagate
            continue

        if var.derivative is None:
            # No gradient reached this node (disconnected)
            continue

        # Get the function that created this variable
        history = var.history
        if history is None or history.last_fn is None:
            continue

        # Call backward to get gradients for inputs
        backward_fn = history.last_fn.backward
        ctx = history.ctx
        input_grads = backward_fn(___, var.derivative)  # Q4: Pass what context?

        # Accumulate gradients to input variables
        for input_var, grad in zip(history.inputs, input_grads):
            if grad is not None:
                input_var.accumulate_derivative(___)  # Q5: Accumulate what?
```

**Hints:**
- Q1: The inputs are stored in history
- Q2: The current variable being visited
- Q3: The sorted list of variables
- Q4: The context saved during forward pass
- Q5: The computed gradient for this input

<details>
<summary>Click to see solution</summary>

```python
def topological_sort(variable: Variable) -> List[Variable]:
    order: List[Variable] = []
    visited: Set[int] = set()

    def visit(var: Variable) -> None:
        var_id = id(var)
        if var_id in visited:
            return
        visited.add(var_id)

        if var.history is not None and var.history.inputs:
            for input_var in var.history.inputs:
                visit(input_var)

        order.append(var)

    visit(variable)
    return order
```

</details>

### 4.4 Understanding the Code

**Question 1:** Why is it necessary to check `var.derivative is None` before processing?

<details>
<summary>Click to review</summary>

A variable might be in the topological order but not connected to the output by any path that carries gradients. For example, if `c = a + b` is computed but only `a` is used later, `b`'s gradient might never be set. Checking for None prevents errors and correctly handles disconnected subgraphs.

</details>

**Match the component to its role in backpropagation:**

| Component | Role (A-E) |
|-----------|------------|
| `topological_sort` | ___ |
| `reversed(sorted_vars)` | ___ |
| `history.last_fn.backward` | ___ |
| `accumulate_derivative` | ___ |
| `var.derivative` | ___ |

**Options:**
- A: Stores the gradient flowing into this node
- B: Orders nodes so children come before parents
- C: Processes output node first, inputs last
- D: Computes local gradients using chain rule
- E: Sums gradients when a variable is used multiple times

<details>
<summary>Click to review answers</summary>

| Component | Role |
|-----------|------|
| `topological_sort` | B: Orders nodes so children come before parents |
| `reversed(sorted_vars)` | C: Processes output node first, inputs last |
| `history.last_fn.backward` | D: Computes local gradients using chain rule |
| `accumulate_derivative` | E: Sums gradients when a variable is used multiple times |
| `var.derivative` | A: Stores the gradient flowing into this node |

</details>

### 4.5 Add backward() to Scalar

Add this method to the `Scalar` class in `scalar.py`:

```python
def backward(self, deriv: float = 1.0) -> None:
    """
    Compute gradients for all variables in the computation graph.

    Args:
        deriv: Gradient of this scalar (default 1.0)
    """
    from .autodiff import backpropagate
    backpropagate(self, deriv)
```

### 4.6 Test and Verify

**Predict:** What are the gradients after this computation?

```python
from minitorch.scalar import Scalar

a = Scalar(2.0)
a.requires_grad_(True)
b = Scalar(3.0)
b.requires_grad_(True)

c = a * b     # c = 6
d = c + a     # d = 6 + 2 = 8
d.backward()

print(f"a.derivative = {a.derivative}")  # d/da
print(f"b.derivative = {b.derivative}")  # d/db
```

<details>
<summary>Click to verify</summary>

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img9.png?raw=true)

Let's trace through:
- d = c + a = a*b + a
- ∂d/∂a = ∂(a*b)/∂a + ∂a/∂a = b + 1 = 3 + 1 = 4
- ∂d/∂b = ∂(a*b)/∂b = a = 2

Note how a's gradient is 4 because a is used twice (in the multiply AND the add).

</details>

### 4.7 Checkpoint

Run the tests:

```bash
pytest tests/test_autodiff.py -v -k "task1_4"
```
![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img3.png?raw=true)


**Self-Assessment:**
- [ ] Topological sort returns correct order
- [ ] Backpropagate computes correct gradients
- [ ] Gradients accumulate when a variable is used multiple times
- [ ] You can trace gradient flow through a computation graph

### 4.8 Experiment: Gradient Checking

Verify autodiff against numerical differentiation:

```python
from minitorch.scalar import Scalar
from minitorch.autodiff import central_difference

def test_function(x_val, y_val):
    x = Scalar(x_val)
    x.requires_grad_(True)
    y = Scalar(y_val)
    y.requires_grad_(True)

    # Compute: z = (x * y) + x.log()
    z = x * y + x.log()
    z.backward()

    # Compare with numerical derivatives
    def f_for_x(x_val):
        return x_val * y_val + math.log(x_val)
    def f_for_y(y_val):
        return x_val * y_val + math.log(x_val)

    numerical_dx = central_difference(f_for_x, x_val)
    numerical_dy = central_difference(f_for_y, y_val)

    print(f"Autodiff: dx={x.derivative:.6f}, dy={y.derivative:.6f}")
    print(f"Numerical: dx={numerical_dx:.6f}, dy={numerical_dy:.6f}")

import math
test_function(2.0, 3.0)
```

<details>
<summary>Click to see result</summary>

```
Autodiff: dx=3.500000, dy=2.000000
Numerical: dx=3.500000, dy=2.000000
```

The autodiff and numerical gradients match, verifying our implementation is correct.

</details>

### 4.9 Experiment: What Happens Without Topological Sort?

Try processing nodes in the wrong order:

```python
# DELIBERATELY BROKEN - processes in wrong order
def broken_backpropagate(variable, deriv=1.0):
    """Process nodes in forward order instead of reverse."""
    sorted_vars = topological_sort(variable)
    # BUG: Not reversing! Processing inputs before outputs

    variable.derivative = deriv

    for var in sorted_vars:  # Wrong order!
        if var.is_leaf() or var.derivative is None:
            continue

        history = var.history
        if history is None or history.last_fn is None:
            continue

        backward_fn = history.last_fn.backward
        input_grads = backward_fn(history.ctx, var.derivative)

        for input_var, grad in zip(history.inputs, input_grads):
            if grad is not None:
                input_var.accumulate_derivative(grad)
```

**Predict:** What gradients will this produce for `a` and `b` in:
```python
a = Scalar(2.0); a.requires_grad_(True)
b = Scalar(3.0); b.requires_grad_(True)
c = a * b
d = c + a
broken_backpropagate(d, 1.0)
```

<details>
<summary>Click to see result</summary>

The broken version processes `a` and `b` before `c` and `d`. Since `c.derivative` and `d.derivative` are not set when the code tries to use them, the gradients propagate incorrectly (or not at all).

With correct order (d → c → a, b): `a.derivative = 4.0`, `b.derivative = 2.0`
With broken order: Gradients may be `None` or incorrect because the code tries to read derivatives before they are computed.

This demonstrates why topological sort is essential — each node must be processed only after all nodes that depend on it have contributed their gradients.

</details>

### What's Next

You have a complete autodiff system — forward pass builds the computation graph, backward pass traverses it to compute gradients. The final chapter puts it all together to train a simple model using gradient descent. This is where theory becomes practice.


## Chapter 5: Training

### Progress Check

| Component | Status |
|-----------|--------|
| Numerical Derivatives | Completed |
| Scalar Forward Pass | Completed |
| Chain Rule (Backward) | Completed |
| Backpropagation | Completed |
| Training | In Progress |

With autodiff working, you can train models by computing gradients and updating parameters.

![dia7](https://raw.githubusercontent.com/poridhiEng/lab-asset/57f5a714eaa25cd262e42f0b075bfe11594eb713/AI-Engineering/Minitorch%20Labs/Module1/images/dia7.svg)

> **Why This Matters**: This is the training loop that powers all of deep learning: compute loss, call backward, update parameters, repeat. Every model from simple linear regression to GPT-4 uses this same pattern. Understanding this loop at the implementation level prepares you for debugging training issues (why is loss not decreasing?), implementing custom optimizers, and understanding why certain hyperparameters matter.

### 5.1 What You Will Build

You will implement:
- A simple training loop
- A basic SGD optimizer
- Training on the simple dataset from Module 0

### 5.2 Think First: Gradient Descent

**Question 1:** If the gradient of loss with respect to weight w is 2.0, and learning rate is 0.1, what should the new weight be if current weight is 5.0?

<details>
<summary>Click to review</summary>

new_w = old_w - learning_rate * gradient
new_w = 5.0 - 0.1 * 2.0 = 4.8

The update moves in the opposite direction of the gradient to minimize loss.

</details>

**Question 2:** Why is it necessary to zero gradients before each backward pass?

<details>
<summary>Click to review</summary>

Gradients accumulate. Without zeroing, the gradient from iteration 2 adds to the gradient from iteration 1, leading to incorrect updates. Each iteration should compute fresh gradients from the current loss.

</details>

### 5.3 Implementation

Create a simple training example in a test file or script:

```
minitorch-module0/
├─ minitorch/
│  ├─ __init__.py
│  ├─ scalar.py
│  ├─ scalar_functions.py
│  ├─ autodiff.py
│  └─ datasets.py
├─ tests/
│  └─ test_scalar.py
└─ training_example.py  <-- create this
```

`training_example.py`

```python
"""
Simple training example using scalar autodiff.
"""

from minitorch.scalar import Scalar
from minitorch.datasets import simple
import random


class SimpleModel:
    """A simple linear classifier: y = sigmoid(w * x + b)"""

    def __init__(self):
        # Initialize parameters
        self.w = Scalar(random.uniform(-1, 1))
        self.w.requires_grad_(True)
        self.b = Scalar(random.uniform(-1, 1))
        self.b.requires_grad_(True)

    def forward(self, x: float) -> Scalar:
        """Predict probability for input x."""
        return (self.w * x + self.b).sigmoid()

    def parameters(self):
        """Return all trainable parameters."""
        return [self.w, self.b]

    def zero_grad(self):
        """Reset all gradients to None."""
        for p in self.parameters():
            p.zero_grad_()


def binary_cross_entropy(pred: Scalar, target: float) -> Scalar:
    """
    Compute binary cross-entropy loss.

    loss = -[y * log(p) + (1-y) * log(1-p)]
    """
    eps = 1e-7  # Numerical stability
    # Update data in-place to preserve the computation graph history
    pred.data = max(eps, min(1 - eps, pred.data))

    if target == 1:
        return -pred.log()
    else:
        return -(Scalar(1.0) - pred).log()


def train_simple():
    """Train on the simple dataset."""

    # Generate data
    X, y = simple(100)

    # Create model
    model = SimpleModel()
    learning_rate = 0.5

    for epoch in range(100):
        total_loss = 0.0
        correct = 0

        for (x_coord, _), label in zip(X, y):
            # Zero gradients
            model.zero_grad()

            # Forward pass
            pred = model.forward(x_coord)

            # Compute loss
            loss = binary_cross_entropy(pred, label)
            total_loss += loss.data

            # Backward pass
            loss.backward()

            # Update parameters (SGD)
            for param in model.parameters():
                if param.derivative is not None:
                    param.data = param.data - learning_rate * param.derivative

            # Track accuracy
            predicted_label = 1 if pred.data > 0.5 else 0
            if predicted_label == label:
                correct += 1

        if epoch % 10 == 0:
            accuracy = correct / len(X)
            print(f"Epoch {epoch}: loss={total_loss/len(X):.4f}, accuracy={accuracy:.2%}")

    print(f"\nFinal parameters: w={model.w.data:.4f}, b={model.b.data:.4f}")
    print(f"Expected decision boundary: x = 0.5")
    print(f"Learned boundary: x = {-model.b.data / model.w.data:.4f}")

if __name__ == "__main__":
    train_simple()
```

### 5.4 Understanding the Code

**Question:** Why is the prediction clamped before computing log in binary_cross_entropy?

<details>
<summary>Click to review</summary>

log(0) is negative infinity, and log(1) needs careful handling. If the prediction is exactly 0 or 1, the loss becomes infinite or undefined. Clamping to [eps, 1-eps] ensures numerical stability while barely affecting the loss value.

</details>

### 5.5 Test and Verify

Run the training script:

```bash
python -c "from training_example import train_simple; train_simple()"
```

**Expected output:**

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img10.png?raw=true)


The model learns to classify points based on whether x > 0.5, matching the dataset's generation rule.

### 5.6 Checkpoint

**Self-Assessment:**
- [ ] Model parameters update in the direction that reduces loss
- [ ] Gradients are zeroed between iterations
- [ ] Accuracy improves over training
- [ ] The learned boundary matches the expected boundary

### 5.7 Experiment: Learning Rate

![dai](https://raw.githubusercontent.com/poridhiEng/lab-asset/7402de8ed060736bbbe7dee41669b42c728992f9/AI-Engineering/Minitorch%20Labs/Module1/images/pp3.drawio.svg)

Try different learning rates:

```python
# Too small - slow convergence
learning_rate = 0.01

# Too large - unstable
learning_rate = 10.0

# Just right
learning_rate = 0.5
```

<details>
<summary>Click to see results</summary>

- **lr=0.01**: Loss decreases very slowly, may need 1000+ epochs
- **lr=10.0**: Loss oscillates wildly or explodes to NaN
- **lr=0.5**: Smooth convergence in ~100 epochs

This demonstrates why learning rate tuning is critical in practice.

</details>

### 5.8 Experiment: Forgetting to Zero Gradients

**Predict:** What happens if you comment out `model.zero_grad()`?

```python
for epoch in range(100):
    for (x_coord, _), label in zip(X, y):
        # model.zero_grad()  # COMMENTED OUT!

        pred = model.forward(x_coord)
        loss = binary_cross_entropy(pred, label)
        loss.backward()

        for param in model.parameters():
            if param.derivative is not None:
                param.data = param.data - learning_rate * param.derivative
```

<details>
<summary>Click to see result</summary>

Gradients accumulate across iterations. After 100 data points, `param.derivative` contains the sum of all 100 gradients instead of just the current one. This causes:

1. Updates become 100x larger than intended
2. The model oscillates wildly or diverges
3. Loss explodes to infinity or NaN

This is one of the most common training bugs. In PyTorch, you must call `optimizer.zero_grad()` at the start of each iteration for the same reason.

</details>

### 5.9 Experiment: Understanding Gradient Flow

Trace the gradients through a simple computation:

```python
a = Scalar(2.0); a.requires_grad_(True)
b = Scalar(3.0); b.requires_grad_(True)

# Forward: c = sigmoid(a * b + a)
temp1 = a * b      # temp1 = 6
temp2 = temp1 + a  # temp2 = 8
c = temp2.sigmoid()  # c ≈ 0.9997

c.backward()

# Trace the backward pass manually:
# dc/dc = 1.0
# dc/dtemp2 = sigmoid(temp2) * (1 - sigmoid(temp2)) ≈ 0.0003
# dtemp2/dtemp1 = 1, dtemp2/da = 1
# dtemp1/da = b = 3, dtemp1/db = a = 2

print(f"a.derivative = {a.derivative}")  # Contributions from both paths
print(f"b.derivative = {b.derivative}")
```

<details>
<summary>Click to verify</summary>

```
a.derivative ≈ 0.0012  # dc/dtemp2 * (dtemp2/da + dtemp2/dtemp1 * dtemp1/da)
                        # = 0.0003 * (1 + 3) = 0.0012
b.derivative ≈ 0.0006  # dc/dtemp2 * dtemp2/dtemp1 * dtemp1/db
                        # = 0.0003 * 1 * 2 = 0.0006
```

Notice how gradients are tiny because sigmoid saturates for large inputs. This is the "vanishing gradient" problem that makes deep networks hard to train with sigmoid activations.

</details>


## Epilogue: The Complete Autodiff System

You have built a complete automatic differentiation system:

![dia](https://raw.githubusercontent.com/poridhiEng/lab-asset/57f5a714eaa25cd262e42f0b075bfe11594eb713/AI-Engineering/Minitorch%20Labs/Module1/images/dia4.svg)

| Component | Purpose | File |
|-----------|---------|------|
| `central_difference` | Numerical gradient checking | `autodiff.py` |
| `Scalar` | Computation-tracking value | `scalar.py` |
| `ScalarFunction` | Differentiable operations | `scalar_functions.py` |
| `topological_sort` | Order nodes for backprop | `autodiff.py` |
| `backpropagate` | Compute all gradients | `autodiff.py` |

### Verification

Run the complete test suite:

```bash
pytest -v -k "task1"
```

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module1/images/img4.png?raw=true)

Compare autodiff against numerical gradients for various functions:

```python
# The gradient checker should show close matches for all operations
```


## The Principles

1. **Record then replay** — Forward pass records operations; backward pass replays them in reverse to compute gradients.

2. **Chain rule is recursive** — Each operation knows its local derivative. The chain rule composes them automatically.

3. **Gradients accumulate** — When a variable is used multiple times, its gradient is the sum of all contributions.

4. **Context bridges forward and backward** — Values saved during forward are used to compute gradients in backward.

5. **Numerical checking validates symbolic** — Always verify new operations against numerical differentiation.

---

## Troubleshooting

### Error: Gradients are None

**Cause:** Variable doesn't have `requires_grad_(True)` set.

**Solution:** Call `var.requires_grad_(True)` on variables you want gradients for.

### Error: Gradients don't match numerical

**Cause:** Incorrect backward implementation.

**Solution:** Check the mathematical derivative formula. Ensure you're using saved values correctly.

### Error: Loss becomes NaN

**Cause:** Numerical instability (log of 0, division by 0, etc.)

**Solution:** Add numerical stability (epsilon) to prevent extreme values.

### Error: Gradients accumulate across iterations

**Cause:** Not zeroing gradients between backward passes.

**Solution:** Call `zero_grad_()` on all parameters before each backward.

---

## Final Setup: Update Package Exports

Now that all components are implemented, update `minitorch/__init__.py` to export the Module 1 components:

```python
from .autodiff import central_difference, topological_sort, backpropagate
from .scalar import Scalar
```

This allows clean imports like:

```python
from minitorch import Scalar, backpropagate
```

---

## Save Your Progress

You have completed Module 1. Commit and push your work:

```bash
git add .
git commit -m "Complete Module 1: Autodifferentiation"
git push origin main
```

Verify all tests pass before pushing:

```bash
pytest -v
```

Your implementation is now saved. You can continue to Module 2 when ready.


## What's Next: Module 2

You have built autodiff for single scalar values. But real neural networks process batches of data with thousands of dimensions. Writing a loop over every scalar would be unbearably slow.

Module 2 (Tensors) extends this system to multi-dimensional arrays:

| Module 1 (Scalar) | Module 2 (Tensor) |
|-------------------|-------------------|
| `Scalar(3.0)` | `Tensor([[1, 2], [3, 4]])` |
| Single value operations | Batched operations |
| One gradient per variable | Gradient has same shape as tensor |
| Conceptually clear | Computationally efficient |

The concepts you learned — computation graphs, forward/backward, chain rule — remain exactly the same. Module 2 applies them to arrays instead of single numbers.

**Preview of Module 2:**
- Task 2.1: Tensor indexing and strides (how multi-dimensional arrays are stored in memory)
- Task 2.2: Broadcasting (how operations between different-shaped tensors work)
- Task 2.3: Tensor operations (map, zip, reduce for tensors)
- Task 2.4: Tensor autodiff (gradients for tensor operations)
- Task 2.5: Training with tensors (batch processing for speed)

---

## Additional Resources

- [Calculus on Computational Graphs](http://colah.github.io/posts/2015-08-Backprop/) — Visual explanation of backpropagation
- [PyTorch Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html) — How PyTorch implements autodiff
- [Automatic Differentiation in ML: a Survey](https://arxiv.org/abs/1502.05767) — Academic overview
