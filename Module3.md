# Module 3 - Parallel Computing

## Introduction

![dia1](https://raw.githubusercontent.com/poridhiEng/lab-asset/2af15e5477ab00069c05de2082fee1ae03660e34/AI-Engineering/Minitorch%20Labs/Module%203/images/dia1.svg)

This lab transforms your tensor operations into high-performance parallel code. You will implement CPU parallelization using Numba, optimize matrix multiplication, and learn GPU programming concepts with CUDA.

By the end, you will have tensor operations that run 10-100x faster than the Python implementations from Module 2.

**Prerequisites:** Completion of Module 2, basic understanding of parallel computing concepts, familiarity with loops and array indexing.

---

## The Minitorch Journey: Module 3 of 5

You are building **Minitorch**, a complete deep learning framework. In Modules 0-2, you built:

- **Mathematical operators** and module system (Module 0)
- **Autodifferentiation** with scalars (Module 1)
- **Tensor operations** with broadcasting and autodiff (Module 2)

![progress](https://raw.githubusercontent.com/poridhiEng/lab-asset/2af15e5477ab00069c05de2082fee1ae03660e34/AI-Engineering/Minitorch%20Labs/Module%203/images/progress.svg)

| Module | Focus | Status |
|--------|-------|--------|
| **0** | Foundations | Completed |
| **1** | Autodifferentiation | Completed |
| **2** | Tensors | Completed |
| **3** (This Lab) | Parallel Computing | In Progress |
| **4** | Deep Learning | Pending |

This module takes the same tensor operations from Module 2 and makes them fast. The algorithms are identical — the difference is how they execute. Instead of processing one element at a time in Python, you will process thousands of elements simultaneously across CPU cores or GPU threads.

---

## Learning Objectives

By the end of this lab, you will be able to:

1. Parallelize tensor operations using Numba's `prange`
2. Implement fast matrix multiplication with direct indexing
3. Implement GPU operations using CUDA (threads, blocks, shared memory)
4. Compare performance between sequential, parallel CPU, and GPU implementations

---

## Prologue: The Challenge

Module 2's tensor system works correctly. You can train neural networks with automatic gradient computation. But training is slow.

Consider matrix multiplication for a single layer:

```python
# Matrix multiply: (batch=64, input=784) @ (784, hidden=256)
# Total operations: 64 * 784 * 256 = 12,845,056 multiply-adds
```

Your Module 2 implementation executes these 12 million operations one at a time in Python. Each operation involves:
- Python function call overhead
- Index computation
- Memory access
- The actual arithmetic (the fast part)

The arithmetic is trivial — modern CPUs can do billions of floating-point operations per second. The overhead dominates.

Parallelization addresses this in two ways:

1. **Numba JIT compilation** eliminates Python overhead by compiling to machine code
2. **Parallel execution** distributes work across CPU cores or GPU threads

A modern CPU has 4-16 cores. A GPU has thousands of cores. By distributing the 12 million operations across these cores, you can achieve dramatic speedups.

The key insight: `tensor_map`, `tensor_zip`, and `tensor_reduce` are **embarrassingly parallel**. Each output element can be computed independently. This makes them ideal candidates for parallelization.

---

## Environment Setup

Set up your environment:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip git
```

Clone your repository containing your previous work:

```bash
cd ~/workspace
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
pip install numba
```

Verify Numba installation:

```bash
python -c "from numba import njit, prange; print('Numba ready')"
```

Verify previous modules are working:

```bash
pytest -v
```

All tests from Modules 0-2 should pass.

Create the new files for Module 3:

```bash
touch minitorch/fast_ops.py
touch minitorch/cuda_ops.py
touch tests/test_tensor_general_.py
```

Update `tests/conftest.py` to add new markers:

```python
def pytest_configure(config):
    # Previous markers...
    # Module 3 markers
    config.addinivalue_line("markers", "task3_1: Task 3.1 parallel operations")
    config.addinivalue_line("markers", "task3_2: Task 3.2 matrix multiply")
    config.addinivalue_line("markers", "task3_3: Task 3.3 CUDA operations")
    config.addinivalue_line("markers", "task3_4: Task 3.4 CUDA matmul")
    config.addinivalue_line("markers", "task3_5: Task 3.5 training benchmark")
```

Add `tests/test_tensor_general_.py`
```python
import random
from typing import Callable, Dict, Iterable, List, Tuple

import numba
from numba import cuda
import pytest
from hypothesis import given, settings
from hypothesis.strategies import DataObject, data, integers, lists, permutations

import minitorch
from minitorch import MathTestVariable, Tensor, TensorBackend, grad_check

from .strategies import assert_close, small_floats
from .tensor_strategies import assert_close_tensor, shaped_tensors, tensors

one_arg, two_arg, red_arg = MathTestVariable._comp_testing()


# The tests in this file only run the main mathematical functions.
# The difference is that they run with different tensor ops backends.

SimpleBackend = minitorch.TensorBackend(minitorch.SimpleOps)
FastTensorBackend = minitorch.TensorBackend(minitorch.FastOps)
shared: Dict[str, TensorBackend] = {"fast": FastTensorBackend}

# ## Task 3.1
backend_tests = [pytest.param("fast", marks=pytest.mark.task3_1)]

# ## Task 3.2
matmul_tests = [pytest.param("fast", marks=pytest.mark.task3_2)]


if cuda.is_available():
    # ## Task 3.3
    backend_tests.append(pytest.param("cuda", marks=pytest.mark.task3_3))

    # ## Task 3.4
    matmul_tests.append(pytest.param("cuda", marks=pytest.mark.task3_4))
    shared["cuda"] = minitorch.TensorBackend(minitorch.CudaOps)


# ## Task 3.1 and 3.3


@given(lists(small_floats, min_size=1))
@pytest.mark.parametrize("backend", backend_tests)
def test_create(backend: str, t1: List[float]) -> None:
    "Create different tensors."
    t2 = minitorch.tensor(t1, backend=shared[backend])
    for i in range(len(t1)):
        assert t1[i] == t2[i]


@given(data())
@settings(max_examples=100)
@pytest.mark.parametrize("fn", one_arg)
@pytest.mark.parametrize("backend", backend_tests)
def test_one_args(
    fn: Tuple[str, Callable[[float], float], Callable[[Tensor], Tensor]],
    backend: str,
    data: DataObject,
) -> None:
    "Run forward for all one arg functions above."
    t1 = data.draw(tensors(backend=shared[backend]))
    name, base_fn, tensor_fn = fn
    t2 = tensor_fn(t1)
    for ind in t2._tensor.indices():
        assert_close(t2[ind], base_fn(t1[ind]))


@given(data())
@settings(max_examples=100)
@pytest.mark.parametrize("fn", two_arg)
@pytest.mark.parametrize("backend", backend_tests)
def test_two_args(
    fn: Tuple[str, Callable[[float, float], float], Callable[[Tensor, Tensor], Tensor]],
    backend: str,
    data: DataObject,
) -> None:
    "Run forward for all two arg functions above."
    t1, t2 = data.draw(shaped_tensors(2, backend=shared[backend]))
    name, base_fn, tensor_fn = fn
    t3 = tensor_fn(t1, t2)
    for ind in t3._tensor.indices():
        assert_close(t3[ind], base_fn(t1[ind], t2[ind]))


@given(data())
@pytest.mark.parametrize("fn", one_arg)
@pytest.mark.parametrize("backend", backend_tests)
def test_one_derivative(
    fn: Tuple[str, Callable[[float], float], Callable[[Tensor], Tensor]],
    backend: str,
    data: DataObject,
) -> None:
    "Run backward for all one arg functions above."
    t1 = data.draw(tensors(backend=shared[backend]))
    name, _, tensor_fn = fn
    grad_check(tensor_fn, t1)


@given(data())
@settings(max_examples=50)
@pytest.mark.parametrize("fn", two_arg)
@pytest.mark.parametrize("backend", backend_tests)
def test_two_grad(
    fn: Tuple[str, Callable[[float, float], float], Callable[[Tensor, Tensor], Tensor]],
    backend: str,
    data: DataObject,
) -> None:
    "Run backward for all two arg functions above."
    t1, t2 = data.draw(shaped_tensors(2, backend=shared[backend]))
    name, _, tensor_fn = fn
    grad_check(tensor_fn, t1, t2)


@given(data())
@settings(max_examples=100)
@pytest.mark.parametrize("fn", red_arg)
@pytest.mark.parametrize("backend", backend_tests)
def test_reduce(
    fn: Tuple[str, Callable[[Iterable[float]], float], Callable[[Tensor], Tensor]],
    backend: str,
    data: DataObject,
) -> None:
    "Run backward for all reduce functions above."
    t1 = data.draw(tensors(backend=shared[backend]))
    name, _, tensor_fn = fn
    grad_check(tensor_fn, t1)


if numba.cuda.is_available():

    @pytest.mark.task3_3
    def test_sum_practice() -> None:
        x = [random.random() for i in range(16)]
        b = minitorch.tensor(x)
        s = b.sum()[0]
        b2 = minitorch.tensor(x, backend=shared["cuda"])
        out = minitorch.sum_practice(b2)
        assert_close(s, out._storage[0])

    @pytest.mark.task3_3
    def test_sum_practice2() -> None:
        x = [random.random() for i in range(64)]
        b = minitorch.tensor(x)
        s = b.sum()[0]
        b2 = minitorch.tensor(x, backend=shared["cuda"])
        out = minitorch.sum_practice(b2)
        assert_close(s, out._storage[0] + out._storage[1])

    @pytest.mark.task3_3
    def test_sum_practice3() -> None:
        x = [random.random() for i in range(48)]
        b = minitorch.tensor(x)
        s = b.sum()[0]
        b2 = minitorch.tensor(x, backend=shared["cuda"])
        out = minitorch.sum_practice(b2)
        assert_close(s, out._storage[0] + out._storage[1])

    @pytest.mark.task3_3
    def test_sum_practice4() -> None:
        x = [random.random() for i in range(32)]
        b = minitorch.tensor(x)
        s = b.sum()[0]
        b2 = minitorch.tensor(x, backend=shared["cuda"])
        out = b2.sum(0)
        assert_close(s, out[0])

    @pytest.mark.task3_3
    def test_sum_practice5() -> None:
        x = [random.random() for i in range(500)]
        b = minitorch.tensor(x)
        s = b.sum()[0]
        b2 = minitorch.tensor(x, backend=shared["cuda"])
        out = b2.sum(0)
        assert_close(s, out[0])

    @pytest.mark.task3_3
    def test_sum_practice_other_dims() -> None:
        x = [[random.random() for i in range(32)] for j in range(16)]
        b = minitorch.tensor(x)
        s = b.sum(1)
        b2 = minitorch.tensor(x, backend=shared["cuda"])
        out = b2.sum(1)
        for i in range(16):
            assert_close(s[i, 0], out[i, 0])

    @pytest.mark.task3_4
    def test_mul_practice1() -> None:
        x1 = [[random.random() for i in range(2)] for j in range(2)]
        y1 = [[random.random() for i in range(2)] for j in range(2)]
        z = minitorch.tensor(x1, backend=shared["fast"]) @ minitorch.tensor(
            y1, backend=shared["fast"]
        )

        x = minitorch.tensor(x1, backend=shared["cuda"])
        y = minitorch.tensor(y1, backend=shared["cuda"])
        z2 = minitorch.mm_practice(x, y)
        for i in range(2):
            for j in range(2):
                assert_close(z[i, j], z2._storage[2 * i + j])

    @pytest.mark.task3_4
    def test_mul_practice2() -> None:
        x1 = [[random.random() for i in range(32)] for j in range(32)]
        y1 = [[random.random() for i in range(32)] for j in range(32)]
        z = minitorch.tensor(x1, backend=shared["fast"]) @ minitorch.tensor(
            y1, backend=shared["fast"]
        )

        x = minitorch.tensor(x1, backend=shared["cuda"])
        y = minitorch.tensor(y1, backend=shared["cuda"])
        z2 = minitorch.mm_practice(x, y)
        for i in range(32):
            for j in range(32):
                assert_close(z[i, j], z2._storage[32 * i + j])

    @pytest.mark.task3_4
    def test_mul_practice3() -> None:
        "Small real example"
        x1 = [[random.random() for i in range(2)] for j in range(2)]
        y1 = [[random.random() for i in range(2)] for j in range(2)]
        z = minitorch.tensor(x1, backend=shared["fast"]) @ minitorch.tensor(
            y1, backend=shared["fast"]
        )

        x = minitorch.tensor(x1, backend=shared["cuda"])
        y = minitorch.tensor(y1, backend=shared["cuda"])
        z2 = x @ y

        for i in range(2):
            for j in range(2):
                assert_close(z[i, j], z2[i, j])

    @pytest.mark.task3_4
    def test_mul_practice4() -> None:
        "Extend to require 2 blocks"
        size = 33
        x1 = [[random.random() for i in range(size)] for j in range(size)]
        y1 = [[random.random() for i in range(size)] for j in range(size)]
        z = minitorch.tensor(x1, backend=shared["fast"]) @ minitorch.tensor(
            y1, backend=shared["fast"]
        )

        x = minitorch.tensor(x1, backend=shared["cuda"])
        y = minitorch.tensor(y1, backend=shared["cuda"])
        z2 = x @ y

        for i in range(size):
            for j in range(size):
                assert_close(z[i, j], z2[i, j])

    @pytest.mark.task3_4
    def test_mul_practice5() -> None:
        "Extend to require a batch"
        size = 33
        x1 = [
            [[random.random() for i in range(size)] for j in range(size)]
            for _ in range(2)
        ]
        y1 = [
            [[random.random() for i in range(size)] for j in range(size)]
            for _ in range(2)
        ]
        z = minitorch.tensor(x1, backend=shared["fast"]) @ minitorch.tensor(
            y1, backend=shared["fast"]
        )

        x = minitorch.tensor(x1, backend=shared["cuda"])
        y = minitorch.tensor(y1, backend=shared["cuda"])
        z2 = x @ y

        for b in range(2):
            for i in range(size):
                for j in range(size):
                    assert_close(z[b, i, j], z2[b, i, j])

    @pytest.mark.task3_4
    def test_mul_practice6() -> None:
        "Extend to require a batch"
        size_a = 45
        size_b = 40
        size_in = 33
        x1 = [
            [[random.random() for i in range(size_in)] for j in range(size_a)]
            for _ in range(2)
        ]
        y1 = [
            [[random.random() for i in range(size_b)] for j in range(size_in)]
            for _ in range(2)
        ]
        z = minitorch.tensor(x1, backend=shared["fast"]) @ minitorch.tensor(
            y1, backend=shared["fast"]
        )

        x = minitorch.tensor(x1, backend=shared["cuda"])
        y = minitorch.tensor(y1, backend=shared["cuda"])
        z2 = x @ y

        for b in range(2):
            for i in range(size_a):
                for j in range(size_b):
                    print(i, j)
                    assert_close(z[b, i, j], z2[b, i, j])


@given(data())
@settings(max_examples=25)
@pytest.mark.parametrize("fn", two_arg)
@pytest.mark.parametrize("backend", backend_tests)
def test_two_grad_broadcast(
    fn: Tuple[str, Callable[[float, float], float], Callable[[Tensor, Tensor], Tensor]],
    backend: str,
    data: DataObject,
) -> None:
    "Run backward for all two arg functions above with broadcast."
    t1, t2 = data.draw(shaped_tensors(2, backend=shared[backend]))
    name, base_fn, tensor_fn = fn

    grad_check(tensor_fn, t1, t2)

    # broadcast check
    grad_check(tensor_fn, t1.sum(0), t2)
    grad_check(tensor_fn, t1, t2.sum(0))


@given(data())
@settings(max_examples=100)
@pytest.mark.parametrize("backend", backend_tests)
def test_permute(backend: str, data: DataObject) -> None:
    "Check permutations for all backends."
    t1 = data.draw(tensors(backend=shared[backend]))
    permutation = data.draw(permutations(range(len(t1.shape))))

    def permute(a: Tensor) -> Tensor:
        return a.permute(*permutation)

    minitorch.grad_check(permute, t1)


@pytest.mark.task3_2
def test_mm2() -> None:
    a = minitorch.rand((2, 3), backend=FastTensorBackend)
    b = minitorch.rand((3, 4), backend=FastTensorBackend)
    c = a @ b

    c2 = (a.view(2, 3, 1) * b.view(1, 3, 4)).sum(1).view(2, 4)

    for ind in c._tensor.indices():
        assert_close(c[ind], c2[ind])

    minitorch.grad_check(lambda a, b: a @ b, a, b)


# ## Task 3.2 and 3.4

# Matrix Multiplication


@given(data())
@pytest.mark.parametrize("backend", matmul_tests)
def test_bmm(backend: str, data: DataObject) -> None:
    small_ints = integers(min_value=2, max_value=4)
    A, B, C, D = (
        data.draw(small_ints),
        data.draw(small_ints),
        data.draw(small_ints),
        data.draw(small_ints),
    )
    a = data.draw(tensors(backend=shared[backend], shape=(D, A, B)))
    b = data.draw(tensors(backend=shared[backend], shape=(1, B, C)))

    c = a @ b
    c2 = (
        (a.contiguous().view(D, A, B, 1) * b.contiguous().view(1, 1, B, C))
        .sum(2)
        .view(D, A, C)
    )
    assert_close_tensor(c, c2)
```


### Project Structure After Module 3

```
minitorch-module0/
├── minitorch/
│   ├── ...                  # Modules 0-2 files
│   ├── fast_ops.py          # NEW: Numba-parallelized operations
│   └── cuda_ops.py          # NEW: GPU operations
├── tests/
│   ├── ...                  # Modules 0-2 tests
│   └── test_fast_ops.py     # NEW: Performance tests
└── project/
    ├── run_fast_tensor.py   # NEW: Fast training script
    └── parallel_check.py    # NEW: Numba diagnostics
```

---

## Chapter 1: Numba Parallelization

Numba compiles Python code to machine code and enables parallel execution. This chapter implements parallel versions of your tensor operations.

![dia1](https://raw.githubusercontent.com/poridhiEng/lab-asset/2af15e5477ab00069c05de2082fee1ae03660e34/AI-Engineering/Minitorch%20Labs/Module%203/images/dia2.svg)

### 1.1 What You Will Build

You will implement parallel versions of three functions in `fast_ops.py`:

| Function | Purpose | Key Optimization |
|----------|---------|------------------|
| `tensor_map` | Apply function element-wise | `prange` for parallel loop |
| `tensor_zip` | Combine two tensors | `prange` for parallel loop |
| `tensor_reduce` | Aggregate along dimension | Parallel outer loop, sequential inner |

### 1.2 Think First: Parallelization Concepts

**Question 1:** Why can `tensor_map` be parallelized completely, but `tensor_reduce` requires care?

<details>
<summary>Click to review</summary>

In `tensor_map`, each output element depends only on one input element. There are no dependencies between iterations — perfect for parallelization.

In `tensor_reduce`, computing `sum([1, 2, 3, 4])` requires accumulating values sequentially: `1 + 2 = 3`, then `3 + 3 = 6`, then `6 + 4 = 10`. If two threads both try to update the accumulator simultaneously, you get race conditions.

The solution: parallelize across output positions (different reduce operations can run in parallel), but keep the inner accumulation loop sequential.

</details>

**Question 2:** What does `@njit(parallel=True)` do differently from `@njit()`?

<details>
<summary>Click to review</summary>

`@njit()` compiles Python to machine code, eliminating interpreter overhead.

`@njit(parallel=True)` additionally enables automatic parallelization of loops marked with `prange`. Numba will distribute iterations across CPU cores.

Without `parallel=True`, `prange` behaves like regular `range` — still JIT compiled but single-threaded.

</details>

**Question 3:** Given a tensor of size 1,000,000 and a CPU with 8 cores, approximately how many elements does each core process in a parallel map?

<details>
<summary>Click to review</summary>

Each core processes approximately 125,000 elements (1,000,000 / 8).

In practice, the distribution may not be perfectly even due to scheduling overhead and load balancing, but this gives the right order of magnitude for the speedup potential.

</details>

### 1.3 Implementation

The implementation uses a helper function `_get_idx` that computes the index for a given dimension directly from a flat ordinal position. This avoids allocating separate index buffer arrays and keeps the code efficient within Numba's parallel loops.

Add the following imports and helper to `minitorch/fast_ops.py`:

```python
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba import njit, prange

from .tensor_data import (
    MAX_DIMS,
    broadcast_index,
    index_to_position,
    shape_broadcast,
    to_index,
)

if TYPE_CHECKING:
    from typing import Callable, Optional
    from .tensor import Tensor
    from .tensor_data import Index, Shape, Storage, Strides
    from .tensor_ops import MapProto, TensorOps


# Helper to convert ordinal to index for a specific dimension
@njit(inline="always")
def _get_idx(ordinal, shape, k):
    """Get the index for dimension k from a flat ordinal position."""
    div = 1
    for s in range(k + 1, len(shape)):
        div *= shape[s]
    return (ordinal // div) % shape[k]
```

Now implement `tensor_map`:

```python
def tensor_map(fn):
    f = fn
    def _map(out, out_shape, out_strides, in_storage, in_shape, in_strides):
        for i in prange(len(out)):  # Q1: What makes this parallel?
            out_pos = 0
            in_pos = 0
            for k in range(len(out_shape)):
                idx_k = _get_idx(i, out_shape, k)
                out_pos += idx_k * out_strides[k]

                # Handle broadcasting: map output dim to input dim
                in_k = k - (len(out_shape) - len(in_shape))
                if in_k >= 0 and in_shape[in_k] > 1:
                    in_pos += ___ * ___  # Q2: Accumulate input position

            out[out_pos] = f(___)  # Q3: Apply function to input element
    return njit(parallel=True)(_map)
```

**Hints:**
- Q1: `prange` distributes iterations across CPU threads for parallel execution
- Q2: `idx_k * in_strides[in_k]` — use the same dimension index with the input stride
- Q3: `in_storage[in_pos]` — read from the computed input position

Now implement `tensor_zip`:

```python
def tensor_zip(fn):
    f = fn
    def _zip(out, out_shape, out_strides, a_storage, a_shape, a_strides, b_storage, b_shape, b_strides):
        for i in prange(len(out)):
            out_pos, a_pos, b_pos = 0, 0, 0
            for k in range(len(out_shape)):
                idx_k = _get_idx(i, out_shape, k)
                out_pos += idx_k * out_strides[k]

                a_k = k - (len(out_shape) - len(a_shape))
                if a_k >= 0 and a_shape[a_k] > 1:
                    a_pos += ___ * ___  # Q4: Accumulate input a position

                b_k = k - (len(out_shape) - len(b_shape))
                if b_k >= 0 and b_shape[b_k] > 1:
                    b_pos += ___ * ___  # Q5: Accumulate input b position

            out[out_pos] = f(___, ___)  # Q6: Apply function to both inputs
    return njit(parallel=True)(_zip)
```

**Hints:**
- Q4: `idx_k * a_strides[a_k]`
- Q5: `idx_k * b_strides[b_k]`
- Q6: `a_storage[a_pos], b_storage[b_pos]`

Now implement `tensor_reduce`:

```python
def tensor_reduce(fn):
    f = fn
    def _reduce(out, out_shape, out_strides, in_storage, in_shape, in_strides, reduce_dim):
        for i in prange(len(out)):  # Parallel over output positions
            out_pos = 0
            in_base_pos = 0
            for k in range(len(out_shape)):
                idx_k = _get_idx(i, out_shape, k)
                out_pos += idx_k * out_strides[k]
                in_base_pos += idx_k * in_strides[k]

            accum = ___  # Q7: Initialize accumulator
            for j in range(in_shape[reduce_dim]):
                accum = f(accum, in_storage[___ + j * ___])  # Q8: Accumulate
            out[out_pos] = accum
    return njit(parallel=True)(_reduce)
```

**Hints:**
- Q7: `out[out_pos]` — start with the current output value (initialized by the caller)
- Q8: `in_base_pos + j * in_strides[reduce_dim]` — step along the reduce dimension using its stride

<details>
<summary>Click to see complete solution</summary>

```python
@njit(inline="always")
def _get_idx(ordinal, shape, k):
    div = 1
    for s in range(k + 1, len(shape)):
        div *= shape[s]
    return (ordinal // div) % shape[k]


def tensor_map(fn):
    f = fn
    def _map(out, out_shape, out_strides, in_storage, in_shape, in_strides):
        for i in prange(len(out)):
            out_pos = 0
            in_pos = 0
            for k in range(len(out_shape)):
                idx_k = _get_idx(i, out_shape, k)
                out_pos += idx_k * out_strides[k]

                in_k = k - (len(out_shape) - len(in_shape))
                if in_k >= 0 and in_shape[in_k] > 1:
                    in_pos += idx_k * in_strides[in_k]

            out[out_pos] = f(in_storage[in_pos])
    return njit(parallel=True)(_map)


def tensor_zip(fn):
    f = fn
    def _zip(out, out_shape, out_strides, a_storage, a_shape, a_strides, b_storage, b_shape, b_strides):
        for i in prange(len(out)):
            out_pos, a_pos, b_pos = 0, 0, 0
            for k in range(len(out_shape)):
                idx_k = _get_idx(i, out_shape, k)
                out_pos += idx_k * out_strides[k]

                a_k = k - (len(out_shape) - len(a_shape))
                if a_k >= 0 and a_shape[a_k] > 1:
                    a_pos += idx_k * a_strides[a_k]

                b_k = k - (len(out_shape) - len(b_shape))
                if b_k >= 0 and b_shape[b_k] > 1:
                    b_pos += idx_k * b_strides[b_k]

            out[out_pos] = f(a_storage[a_pos], b_storage[b_pos])
    return njit(parallel=True)(_zip)


def tensor_reduce(fn):
    f = fn
    def _reduce(out, out_shape, out_strides, in_storage, in_shape, in_strides, reduce_dim):
        for i in prange(len(out)):
            out_pos = 0
            in_base_pos = 0
            for k in range(len(out_shape)):
                idx_k = _get_idx(i, out_shape, k)
                out_pos += idx_k * out_strides[k]
                in_base_pos += idx_k * in_strides[k]

            accum = out[out_pos]
            for j in range(in_shape[reduce_dim]):
                accum = f(accum, in_storage[in_base_pos + j * in_strides[reduce_dim]])
            out[out_pos] = accum
    return njit(parallel=True)(_reduce)
```

</details>

### 1.4 Understanding the Code

**Matching Exercise:** Match each optimization to its benefit.

| Optimization | Benefit (A-D) |
|--------------|---------------|
| `prange` instead of `range` | ___ |
| `@njit(inline="always")` on `_get_idx` | ___ |
| `@njit(parallel=True)` | ___ |
| Inline broadcasting (no index buffers) | ___ |

**Options:**
- A: Eliminates function call overhead for the helper
- B: Enables parallel execution of the decorated function
- C: Marks loop for parallel distribution across CPU cores
- D: Avoids allocating temporary arrays inside the parallel loop

<details>
<summary>Click to verify</summary>

| Optimization | Answer |
|--------------|--------|
| `prange` instead of `range` | C |
| `@njit(inline="always")` on `_get_idx` | A |
| `@njit(parallel=True)` | B |
| Inline broadcasting (no index buffers) | D |

</details>

### 1.5 Test and Verify

Run the parallel diagnostics to verify parallelization:

```bash
python project/parallel_check.py
```
![img2](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%203/images/img6.png?raw=true)

This script shows whether Numba successfully parallelized your loops.

Run the tests:

```bash
pytest -m task3_1 -v
```

![img2](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%203/images/img2.png?raw=true)

**Tip:** If tests fail with JIT errors, run with JIT disabled for clearer error messages:

```bash
NUMBA_DISABLE_JIT=1 pytest -m task3_1 -v
```

### 1.6 Checkpoint

**Self-Assessment:**
- [ ] `tensor_map` uses `prange` for parallel iteration
- [ ] `tensor_zip` handles broadcasting with inline dimension mapping
- [ ] `tensor_reduce` has parallel outer loop and sequential inner loop
- [ ] `_get_idx` helper computes dimension indices from flat ordinal position

### 1.7 Experiment: Measuring Speedup

```python
import time
import numpy as np
from minitorch.tensor_ops import tensor_map as slow_map
from minitorch.fast_ops import tensor_map as fast_map

def neg(x):
    return -x

# Create test data
size = 1_000_000
storage = np.random.randn(size)
out = np.zeros(size)
shape = np.array([size])
strides = np.array([1])

# Warm up JIT
fast_fn = fast_map(neg)
fast_fn(out, shape, strides, storage, shape, strides)

# Time slow version
start = time.time()
slow_fn = slow_map(neg)
for _ in range(10):
    slow_fn(out, shape, strides, storage, shape, strides)
slow_time = time.time() - start

# Time fast version
start = time.time()
for _ in range(100):
    fast_fn(out, shape, strides, storage, shape, strides)
fast_time = time.time() - start

print(f"Slow: {slow_time:.3f}s for 10 iterations")
print(f"Fast: {fast_time:.3f}s for 100 iterations")
print(f"Speedup: ~{(slow_time * 10) / fast_time:.1f}x")
```

---

## Chapter 2: Fast Matrix Multiplication

Matrix multiplication is the dominant operation in neural network training. This chapter implements a direct, optimized version that avoids the intermediate tensor from broadcasting.

![dia1](https://raw.githubusercontent.com/poridhiEng/lab-asset/2af15e5477ab00069c05de2082fee1ae03660e34/AI-Engineering/Minitorch%20Labs/Module%203/images/dia3.svg)

### 2.1 What You Will Build

You will implement `_tensor_matrix_multiply` in `fast_ops.py`:

```python
# Computes: out[n, i, j] = sum_k(a[n, i, k] * b[n, k, j])
```

### 2.2 Think First: Why Direct Implementation

In Module 2, you computed matrix multiplication using broadcast and reduce:

```python
# (2, 4) @ (4, 3) via broadcasting
intermediate = a.view(2, 4, 1) * b.view(1, 4, 3)  # Shape: (2, 4, 3)
result = intermediate.sum(dim=1)                    # Shape: (2, 3)
```

**Question 1:** What is the problem with this approach?

<details>
<summary>Click to review</summary>

The intermediate tensor has size 2 * 4 * 3 = 24 elements, larger than either input. For real neural network layers:
- (64, 784) @ (784, 256) creates intermediate of size 64 * 784 * 256 = 12.8 million elements
- This wastes memory and memory bandwidth
- The reduce operation may need to save this tensor for backward pass

Direct implementation computes each output element without materializing the intermediate.

</details>

**Question 2:** For output element `out[0, 1, 2]`, which elements of `a` and `b` are needed?

<details>
<summary>Click to review</summary>

For `out[n=0, i=1, j=2]`:
- From `a`: `a[0, 1, 0], a[0, 1, 1], a[0, 1, 2], ...` (row 1 of batch 0)
- From `b`: `b[0, 0, 2], b[0, 1, 2], b[0, 2, 2], ...` (column 2 of batch 0)

The formula is: `out[n, i, j] = sum_k(a[n, i, k] * b[n, k, j])`

</details>

### 2.3 Implementation

Add to `fast_ops.py`:

```python
def _tensor_matrix_multiply(
    out, out_shape, out_strides,
    a_storage, a_shape, a_strides,
    b_storage, b_shape, b_strides
):
    """
    NUMBA tensor matrix multiply function.

    Should work for any tensor shapes that broadcast as long as:
        assert a_shape[-1] == b_shape[-2]

    Optimizations:
    * Outer loop in parallel
    * No index buffers or function calls
    * Inner loop should have no global writes, 1 multiply
    """
    # Handle batch dimension broadcasting
    a_batch_stride = a_strides[0] if a_shape[0] > 1 else 0
    b_batch_stride = b_strides[0] if b_shape[0] > 1 else 0

    # TODO: Implement for Task 3.2

    # Dimensions
    batch_size = out_shape[0]
    M = out_shape[1]  # Rows of output (and a)
    N = out_shape[2]  # Cols of output (and b)
    K = a_shape[2]    # Shared dimension

    # Parallel over batch dimension
    for n in prange(batch_size):
        for i in range(M):
            for j in range(N):
                # Calculate the output position using strides directly
                out_pos = (
                    n * out_strides[0] +
                    i * out_strides[1] +
                    j * out_strides[2]
                )

                # Accumulate dot product
                acc = 0.0
                for k in range(K):
                    a_pos = (
                        n * a_batch_stride +
                        i * ___ +  # Q1: Row stride for a
                        k * ___    # Q2: Column stride for a
                    )
                    b_pos = (
                        n * b_batch_stride +
                        k * ___ +  # Q3: Row stride for b
                        j * ___    # Q4: Column stride for b
                    )
                    acc += a_storage[a_pos] * b_storage[b_pos]

                out[out_pos] = acc


tensor_matrix_multiply = njit(parallel=True, fastmath=True)(_tensor_matrix_multiply)
```

**Hints:**
- Q1: `a_strides[1]` — row stride for matrix a
- Q2: `a_strides[2]` — column stride for matrix a
- Q3: `b_strides[1]` — row stride for matrix b
- Q4: `b_strides[2]` — column stride for matrix b

<details>
<summary>Click to see complete solution</summary>

```python
def _tensor_matrix_multiply(
    out, out_shape, out_strides,
    a_storage, a_shape, a_strides,
    b_storage, b_shape, b_strides
):
    a_batch_stride = a_strides[0] if a_shape[0] > 1 else 0
    b_batch_stride = b_strides[0] if b_shape[0] > 1 else 0

    batch_size = out_shape[0]
    M = out_shape[1]
    N = out_shape[2]
    K = a_shape[2]

    for n in prange(batch_size):
        for i in range(M):
            for j in range(N):
                out_pos = (
                    n * out_strides[0] +
                    i * out_strides[1] +
                    j * out_strides[2]
                )

                acc = 0.0
                for k in range(K):
                    a_pos = (
                        n * a_batch_stride +
                        i * a_strides[1] +
                        k * a_strides[2]
                    )
                    b_pos = (
                        n * b_batch_stride +
                        k * b_strides[1] +
                        j * b_strides[2]
                    )
                    acc += a_storage[a_pos] * b_storage[b_pos]

                out[out_pos] = acc


tensor_matrix_multiply = njit(parallel=True, fastmath=True)(_tensor_matrix_multiply)
```

</details>

### 2.4 Test and Verify

```bash
pytest -m task3_2 -v
```

![img2](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%203/images/img3.png?raw=true)

### 2.5 The FastOps Class

The functions you implemented (`tensor_map`, `tensor_zip`, `tensor_reduce`, `tensor_matrix_multiply`) are low-level Numba kernels. To integrate them into the Minitorch framework, wrap them in a `FastOps` class that matches the `TensorOps` interface.

Add the `FastOps` class to `fast_ops.py` (before the `_get_idx` helper and kernel implementations):

```python
class FastOps:
    cuda = False

    @staticmethod
    def map(fn):
        "See `tensor_ops.py`"
        f = tensor_map(njit()(fn))

        def ret(a, out=None):
            if out is None:
                out = a.zeros(a.shape)
            f(*out.tuple(), *a.tuple())
            return out

        return ret

    @staticmethod
    def cmap(fn):
        f = FastOps.map(fn)

        def ret(a, out):
            return f(a, out)

        return ret

    @staticmethod
    def zip(fn):
        "See `tensor_ops.py`"
        f = tensor_zip(njit()(fn))

        def ret(a, b):
            c_shape = shape_broadcast(a.shape, b.shape)
            out = a.zeros(c_shape)
            f(*out.tuple(), *a.tuple(), *b.tuple())
            return out

        return ret

    @staticmethod
    def reduce(fn, start=0.0):
        "See `tensor_ops.py`"
        f = tensor_reduce(njit()(fn))

        def ret(a, dim):
            out_shape = list(a.shape)
            out_shape[dim] = 1
            out = a.zeros(tuple(out_shape))
            out._tensor._storage[:] = start
            f(*out.tuple(), *a.tuple(), dim)
            return out

        return ret

    @staticmethod
    def matrix_multiply(a, b):
        both_2d = 0
        if len(a.shape) == 2:
            a = a.contiguous().view(1, a.shape[0], a.shape[1])
            both_2d += 1
        if len(b.shape) == 2:
            b = b.contiguous().view(1, b.shape[0], b.shape[1])
            both_2d += 1
        both_2d = both_2d == 2

        ls = list(shape_broadcast(a.shape[:-2], b.shape[:-2]))
        ls.append(a.shape[-2])
        ls.append(b.shape[-1])
        assert a.shape[-1] == b.shape[-2]
        out = a.zeros(tuple(ls))

        tensor_matrix_multiply(*out.tuple(), *a.tuple(), *b.tuple())

        # Undo 3d if we added it.
        if both_2d:
            out = out.view(out.shape[1], out.shape[2])
        return out
```

Note: Place `FastOps` **before** the kernel implementations in the file, since the class references `tensor_map`, `tensor_zip`, `tensor_reduce`, and `tensor_matrix_multiply` which are defined below it. Python resolves these at call time (not definition time), so this ordering works.

### 2.6 Update `__init__.py`

Now that `fast_ops.py` is complete with both the kernels and the `FastOps` class, update `minitorch/__init__.py` to make the fast backend available:

Add this line:

```python
from .fast_ops import *  # noqa: F401,F403
```

Your `__init__.py` should now look like:

```python
from .autodiff import central_difference, History
from .scalar import Scalar
from . import operators
from .tensor_data import TensorData, IndexingError, shape_broadcast
from .operators import prod
from .tensor import Tensor
from .tensor_functions import tensor, zeros, rand
from .optim import SGD
from .testing import MathTestVariable, grad_check
from .tensor_ops import SimpleBackend
from .module import Module, Parameter
from .fast_ops import *  # noqa: F401,F403    # NEW: fast CPU backend
from .tensor_ops import *  # noqa: F401,F403
```

This makes `FastOps` accessible, enabling:

```python
backend = minitorch.TensorBackend(FastOps)
```

### 2.7 Checkpoint

**Self-Assessment:**
- [ ] Matrix multiply handles batch broadcasting correctly
- [ ] Direct indexing avoids intermediate tensor allocation
- [ ] Outer loop is parallelized
- [ ] Inner accumulation uses local variable (no global writes)
- [ ] `FastOps` class wraps all four kernel functions
- [ ] `__init__.py` exports `FastOps` via wildcard import

---

## Chapter 3: CUDA Fundamentals

GPUs offer thousands of parallel execution units. This chapter implements GPU versions of the tensor operations using CUDA through Numba.

### 3.1 GPU Programming Model

GPUs organize computation into a hierarchy:

![dia1](https://raw.githubusercontent.com/poridhiEng/lab-asset/2af15e5477ab00069c05de2082fee1ae03660e34/AI-Engineering/Minitorch%20Labs/Module%203/images/dia4.svg)

```
Grid (all threads for one kernel launch)
├── Block 0
│   ├── Thread 0, 1, 2, ... (up to 1024)
│   └── Shared Memory (fast, block-local)
├── Block 1
│   ├── Thread 0, 1, 2, ...
│   └── Shared Memory
└── Block N...
```

**Key Concepts:**

| Concept | Description |
|---------|-------------|
| Thread | Single execution unit with local memory |
| Block | Group of threads that can share memory |
| Grid | Collection of blocks for one kernel |
| Shared Memory | Fast memory accessible by all threads in a block |
| Global Memory | Slow memory accessible by all threads |

### 3.2 Think First: Thread Indexing

**Question 1:** In a grid with 4 blocks of 256 threads each, what is the global index of thread 100 in block 2?

<details>
<summary>Click to review</summary>

Global index = blockIdx * blockDim + threadIdx
Global index = 2 * 256 + 100 = 612

This thread is responsible for processing element 612 of the output tensor.

</details>

**Question 2:** Why do GPUs use blocks instead of one flat array of threads?

<details>
<summary>Click to review</summary>

1. **Shared memory**: Threads in a block can communicate through fast shared memory
2. **Synchronization**: Threads in a block can synchronize with each other
3. **Hardware mapping**: Blocks map to GPU streaming multiprocessors (SMs)
4. **Scalability**: Different GPUs have different numbers of SMs; blocks distribute automatically

</details>

### 3.3 CUDA Implementation

Create `minitorch/cuda_ops.py` with the imports and constants:

```python
from numba import cuda
import numba
import numpy as np
from .tensor_data import (
    MAX_DIMS,
    to_index,
    index_to_position,
    broadcast_index,
)

THREADS_PER_BLOCK = 32
```

Implement `tensor_map` for CUDA:

```python
def tensor_map(fn):
    f = cuda.jit(device=True)(fn)
    @cuda.jit()
    def _map(out, out_shape, out_strides, out_size, in_storage, in_shape, in_strides):
        i = ___  # Q1: Compute global thread index
        if i < ___:  # Q2: Bounds check
            out_index = cuda.local.array(MAX_DIMS, numba.int32)
            in_index = cuda.local.array(MAX_DIMS, numba.int32)
            to_index(i, out_shape, out_index)
            broadcast_index(out_index, out_shape, in_shape, in_index)
            o = index_to_position(out_index, out_strides)
            j = index_to_position(in_index, in_strides)
            out[o] = f(___)  # Q3: Apply function
    return _map
```

**Hints:**
- Q1: `cuda.grid(1)` — get 1D global thread index
- Q2: `out_size` — threads beyond tensor size must not write
- Q3: `in_storage[j]` — read from computed input position

Implement `tensor_zip` for CUDA:

```python
def tensor_zip(fn):
    f = cuda.jit(device=True)(fn)
    @cuda.jit()
    def _zip(out, out_shape, out_strides, out_size, a_storage, a_shape, a_strides, b_storage, b_shape, b_strides):
        i = cuda.grid(1)
        if i < out_size:
            out_index = cuda.local.array(MAX_DIMS, numba.int32)
            a_index = cuda.local.array(MAX_DIMS, numba.int32)
            b_index = cuda.local.array(MAX_DIMS, numba.int32)
            to_index(i, out_shape, out_index)
            broadcast_index(out_index, out_shape, a_shape, a_index)
            broadcast_index(out_index, out_shape, b_shape, b_index)
            o = index_to_position(out_index, out_strides)
            j = index_to_position(a_index, a_strides)
            k = index_to_position(b_index, b_strides)
            out[o] = f(___, ___)  # Q4: Apply function to both inputs
    return _zip
```

**Hints:**
- Q4: `a_storage[j], b_storage[k]`

Implement `tensor_reduce` for CUDA:

```python
def tensor_reduce(fn, reduce_value):
    f = cuda.jit(device=True)(fn)
    @cuda.jit()
    def _reduce(out, out_shape, out_strides, out_size, a_storage, a_shape, a_strides, reduce_dim, reduce_val):
        i = cuda.grid(1)
        if i < out_size:
            out_index = cuda.local.array(MAX_DIMS, numba.int32)
            to_index(i, out_shape, out_index)
            o = index_to_position(out_index, out_strides)
            acc = ___  # Q5: Initialize accumulator
            for s in range(a_shape[reduce_dim]):
                out_index[reduce_dim] = s
                j = index_to_position(out_index, a_strides)
                acc = f(acc, ___)  # Q6: Accumulate
            out[o] = acc
    return _reduce
```

**Hints:**
- Q5: `reduce_val` — use the provided initial value
- Q6: `a_storage[j]` — read from computed position

**Launching the kernels:**

```python
# For a tensor of size 1,000,000
threadsperblock = THREADS_PER_BLOCK  # 32
blockspergrid = (1_000_000 + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK

kernel[blockspergrid, threadsperblock](out, out_shape, out_strides, out_size, ...)
```

<details>
<summary>Click to see complete solution</summary>

```python
def tensor_map(fn):
    f = cuda.jit(device=True)(fn)
    @cuda.jit()
    def _map(out, out_shape, out_strides, out_size, in_storage, in_shape, in_strides):
        i = cuda.grid(1)
        if i < out_size:
            out_index = cuda.local.array(MAX_DIMS, numba.int32)
            in_index = cuda.local.array(MAX_DIMS, numba.int32)
            to_index(i, out_shape, out_index)
            broadcast_index(out_index, out_shape, in_shape, in_index)
            o = index_to_position(out_index, out_strides)
            j = index_to_position(in_index, in_strides)
            out[o] = f(in_storage[j])
    return _map


def tensor_zip(fn):
    f = cuda.jit(device=True)(fn)
    @cuda.jit()
    def _zip(out, out_shape, out_strides, out_size, a_storage, a_shape, a_strides, b_storage, b_shape, b_strides):
        i = cuda.grid(1)
        if i < out_size:
            out_index = cuda.local.array(MAX_DIMS, numba.int32)
            a_index = cuda.local.array(MAX_DIMS, numba.int32)
            b_index = cuda.local.array(MAX_DIMS, numba.int32)
            to_index(i, out_shape, out_index)
            broadcast_index(out_index, out_shape, a_shape, a_index)
            broadcast_index(out_index, out_shape, b_shape, b_index)
            o = index_to_position(out_index, out_strides)
            j = index_to_position(a_index, a_strides)
            k = index_to_position(b_index, b_strides)
            out[o] = f(a_storage[j], b_storage[k])
    return _zip


def tensor_reduce(fn, reduce_value):
    f = cuda.jit(device=True)(fn)
    @cuda.jit()
    def _reduce(out, out_shape, out_strides, out_size, a_storage, a_shape, a_strides, reduce_dim, reduce_val):
        i = cuda.grid(1)
        if i < out_size:
            out_index = cuda.local.array(MAX_DIMS, numba.int32)
            to_index(i, out_shape, out_index)
            o = index_to_position(out_index, out_strides)
            acc = reduce_val
            for s in range(a_shape[reduce_dim]):
                out_index[reduce_dim] = s
                j = index_to_position(out_index, a_strides)
                acc = f(acc, a_storage[j])
            out[o] = acc
    return _reduce
```

</details>

### 3.4 CUDA Reduce with Shared Memory: Sum Practice

Reduction on GPU can use shared memory for efficient block-level aggregation. The `_sum_practice` kernel demonstrates this pattern — each block reduces its elements using a tree-based approach in shared memory:

```python
@cuda.jit()
def _sum_practice(out, in_storage, size):
    BLOCK_SIZE = 32
    cache = cuda.shared.array(BLOCK_SIZE, numba.float64)
    i = cuda.grid(1)
    local_i = cuda.threadIdx.x
    block_id = cuda.blockIdx.x

    # Step 1: Load data into shared memory
    if i < size:
        cache[local_i] = ___  # Q7: Load from global memory
    else:
        cache[local_i] = 0.0
    cuda.syncthreads()

    # Step 2: Tree-based parallel reduction within block
    s = ___  # Q8: Starting stride (half of BLOCK_SIZE)
    while s > 0:
        if local_i < s:
            cache[local_i] += cache[local_i + s]
        cuda.syncthreads()
        s //= 2

    # Step 3: Thread 0 writes block result to global memory
    if local_i == 0:
        out[block_id] = cache[0]


def sum_practice(a):
    (size,) = a.shape
    out = a.zeros((2,))
    threadsperblock = 32
    blockspergrid = 2
    _sum_practice[blockspergrid, threadsperblock](
        out._tensor._storage, a._tensor._storage, size
    )
    return out
```

**Hints:**
- Q7: `in_storage[i]` — each thread loads one element from global memory
- Q8: `16` — start with half the block size, halving each iteration

<details>
<summary>Click to see complete solution</summary>

```python
@cuda.jit()
def _sum_practice(out, in_storage, size):
    BLOCK_SIZE = 32
    cache = cuda.shared.array(BLOCK_SIZE, numba.float64)
    i = cuda.grid(1)
    local_i = cuda.threadIdx.x
    block_id = cuda.blockIdx.x

    if i < size:
        cache[local_i] = in_storage[i]
    else:
        cache[local_i] = 0.0
    cuda.syncthreads()

    s = 16
    while s > 0:
        if local_i < s:
            cache[local_i] += cache[local_i + s]
        cuda.syncthreads()
        s //= 2

    if local_i == 0:
        out[block_id] = cache[0]


def sum_practice(a):
    (size,) = a.shape
    out = a.zeros((2,))
    threadsperblock = 32
    blockspergrid = 2
    _sum_practice[blockspergrid, threadsperblock](
        out._tensor._storage, a._tensor._storage, size
    )
    return out
```

</details>

### 3.5 Pre-computed Benchmark Results

Since GPU hardware may not be available, here are typical benchmark results:

| Operation | CPU (Module 2) | CPU Parallel | GPU |
|-----------|----------------|--------------|-----|
| Map (1M elements) | 50ms | 8ms | 0.5ms |
| Matmul (512x512) | 2000ms | 200ms | 5ms |
| Training epoch (batch=64) | 30s | 3s | 0.3s |

**Key observations:**
- CPU parallelization: 6-10x speedup
- GPU: 100-400x speedup over sequential CPU
- Larger batch sizes show greater GPU advantage

### 3.6 Checkpoint

**Self-Assessment:**
- [ ] You can explain the thread/block/grid hierarchy
- [ ] You understand how `cuda.grid(1)` computes global thread indices
- [ ] You can describe why shared memory is useful for reduction
- [ ] You understand the tree-based reduction pattern in `_sum_practice`

---

## Chapter 4: CUDA Matrix Multiplication

Matrix multiplication on GPU uses shared memory to reduce global memory access. This chapter implements the tiled algorithm.

### 4.1 The Tiled Algorithm

Naive CUDA matmul: each thread computes one output element, reading K elements from each input:

```
For out[i, j]:
    Read a[i, 0], a[i, 1], ..., a[i, K-1]  # K reads
    Read b[0, j], b[1, j], ..., b[K-1, j]  # K reads
```

Problem: Many threads read the same values. Global memory is slow.

Tiled solution: Load tiles into shared memory, then compute:

```
1. Load TILE_SIZE x TILE_SIZE block of A into shared memory
2. Load TILE_SIZE x TILE_SIZE block of B into shared memory
3. Synchronize threads
4. Compute partial products using shared memory (fast)
5. Repeat for next tiles
6. Write final result to global memory
```

### 4.2 Implementation

```python
@cuda.jit()
def _mm_kernel(out, out_shape, out_strides, a_storage, a_shape, a_strides, b_storage, b_shape, b_strides):
    TILE = 32

    # Shared memory tiles
    a_shared = cuda.shared.array((TILE, TILE), numba.float64)
    b_shared = cuda.shared.array((TILE, TILE), numba.float64)

    # Thread and block indices
    batch = cuda.blockIdx.z
    ti, tj = cuda.threadIdx.x, cuda.threadIdx.y
    i, j = cuda.blockIdx.x * TILE + ti, cuda.blockIdx.y * TILE + tj

    M, K, L = a_shape[1], a_shape[2], b_shape[2]

    acc = 0.0
    for k_start in range(0, K, TILE):
        # 1. Zero shared memory and sync
        a_shared[ti, tj] = 0.0
        b_shared[ti, tj] = 0.0
        cuda.syncthreads()

        # 2. Load tiles with boundary checks
        if i < M and (k_start + tj) < K:
            a_shared[ti, tj] = a_storage[
                (batch % a_shape[0]) * a_strides[0] +
                i * ___ +                    # Q1: Row stride
                (k_start + tj) * ___         # Q2: Column stride
            ]
        if (k_start + ti) < K and j < L:
            b_shared[ti, tj] = b_storage[
                (batch % b_shape[0]) * b_strides[0] +
                (k_start + ti) * ___ +       # Q3: Row stride
                j * ___                      # Q4: Column stride
            ]
        cuda.syncthreads()

        # 3. Compute partial products from shared memory
        for k_off in range(TILE):
            if (k_start + k_off) < K:
                acc += a_shared[ti, k_off] * b_shared[k_off, tj]
        cuda.syncthreads()

    # Write result
    if i < M and j < L:
        idx = batch * out_strides[0] + i * out_strides[1] + j * out_strides[2]
        out[idx] = acc
```

**Hints:**
- Q1: `a_strides[1]` — row stride for matrix a
- Q2: `a_strides[2]` — column stride for matrix a
- Q3: `b_strides[1]` — row stride for matrix b
- Q4: `b_strides[2]` — column stride for matrix b

**Launching the kernel:**

```python
def matrix_multiply_launcher(out, a, b):
    def get_meta(t):
        s = list(t.shape)
        st = list(t.strides)
        while len(s) < 3:
            s, st = [1] + s, [0] + st
        return np.array(s, dtype=np.int32), np.array(st, dtype=np.int32)

    s_out, str_out = get_meta(out._tensor)
    s_a, str_a = get_meta(a._tensor)
    s_b, str_b = get_meta(b._tensor)

    TILE = 32
    blockspergrid = (
        (s_out[1] + TILE - 1) // TILE,
        (s_out[2] + TILE - 1) // TILE,
        s_out[0]
    )
    _mm_kernel[blockspergrid, (TILE, TILE, 1)](
        out._tensor._storage, s_out, str_out,
        a._tensor._storage, s_a, str_a,
        b._tensor._storage, s_b, str_b
    )
```

<details>
<summary>Click to see complete solution</summary>

```python
@cuda.jit()
def _mm_kernel(out, out_shape, out_strides, a_storage, a_shape, a_strides, b_storage, b_shape, b_strides):
    TILE = 32
    a_shared = cuda.shared.array((TILE, TILE), numba.float64)
    b_shared = cuda.shared.array((TILE, TILE), numba.float64)

    batch = cuda.blockIdx.z
    ti, tj = cuda.threadIdx.x, cuda.threadIdx.y
    i, j = cuda.blockIdx.x * TILE + ti, cuda.blockIdx.y * TILE + tj

    M, K, L = a_shape[1], a_shape[2], b_shape[2]

    acc = 0.0
    for k_start in range(0, K, TILE):
        a_shared[ti, tj] = 0.0
        b_shared[ti, tj] = 0.0
        cuda.syncthreads()

        if i < M and (k_start + tj) < K:
            a_shared[ti, tj] = a_storage[(batch % a_shape[0]) * a_strides[0] + i * a_strides[1] + (k_start + tj) * a_strides[2]]
        if (k_start + ti) < K and j < L:
            b_shared[ti, tj] = b_storage[(batch % b_shape[0]) * b_strides[0] + (k_start + ti) * b_strides[1] + j * b_strides[2]]
        cuda.syncthreads()

        for k_off in range(TILE):
            if (k_start + k_off) < K:
                acc += a_shared[ti, k_off] * b_shared[k_off, tj]
        cuda.syncthreads()

    if i < M and j < L:
        idx = batch * out_strides[0] + i * out_strides[1] + j * out_strides[2]
        out[idx] = acc


def matrix_multiply_launcher(out, a, b):
    def get_meta(t):
        s = list(t.shape)
        st = list(t.strides)
        while len(s) < 3:
            s, st = [1] + s, [0] + st
        return np.array(s, dtype=np.int32), np.array(st, dtype=np.int32)

    s_out, str_out = get_meta(out._tensor)
    s_a, str_a = get_meta(a._tensor)
    s_b, str_b = get_meta(b._tensor)

    TILE = 32
    blockspergrid = (
        (s_out[1] + TILE - 1) // TILE,
        (s_out[2] + TILE - 1) // TILE,
        s_out[0]
    )
    _mm_kernel[blockspergrid, (TILE, TILE, 1)](
        out._tensor._storage, s_out, str_out,
        a._tensor._storage, s_a, str_a,
        b._tensor._storage, s_b, str_b
    )
```

</details>

### 4.3 Why Tiling Works

Consider computing a 512x512 output from 512x512 inputs:

**Naive approach:**
- Each output element: 512 global memory reads from A, 512 from B
- Total: 512 * 512 * 1024 = 268 million global memory reads

**Tiled approach (TILE_SIZE=32):**
- Load 32x32 tile of A: 1024 reads, used by 1024 threads
- Each element read once per tile, reused 32 times
- Total: ~16x fewer global memory reads

### 4.4 The CudaOps Class

Just like `FastOps` wraps the CPU kernels, `CudaOps` wraps the CUDA kernels into the `TensorOps` interface. Add to `cuda_ops.py`:

```python
class CudaOps:
    cuda = True

    @staticmethod
    def map(fn):
        f = tensor_map(fn)
        def ret(a):
            out = a.zeros(a.shape)
            blockspergrid = (out.size + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
            f[blockspergrid, THREADS_PER_BLOCK](
                out._tensor._storage, out._tensor._shape, out._tensor._strides, out.size,
                a._tensor._storage, a._tensor._shape, a._tensor._strides
            )
            return out
        return ret

    @staticmethod
    def zip(fn):
        f = tensor_zip(fn)
        def ret(a, b):
            out_shape = _broadcast_shape(a.shape, b.shape)
            out = a.zeros(out_shape)
            blockspergrid = (out.size + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
            f[blockspergrid, THREADS_PER_BLOCK](
                out._tensor._storage, out._tensor._shape, out._tensor._strides, out.size,
                a._tensor._storage, a._tensor._shape, a._tensor._strides,
                b._tensor._storage, b._tensor._shape, b._tensor._strides
            )
            return out
        return ret

    @staticmethod
    def reduce(fn, start=0.0):
        f = tensor_reduce(fn, start)
        def ret(a, dim):
            out_shape = list(a.shape)
            out_shape[dim] = 1
            out = a.zeros(tuple(out_shape))
            blockspergrid = (out.size + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
            f[blockspergrid, THREADS_PER_BLOCK](
                out._tensor._storage, out._tensor._shape, out._tensor._strides, out.size,
                a._tensor._storage, a._tensor._shape, a._tensor._strides,
                int(dim), start
            )
            return out
        return ret

    @staticmethod
    def matrix_multiply(a, b):
        s1, s2 = a.shape, b.shape
        res_shape = (s1[0], s1[1], s2[2]) if len(s1) == 3 else (s1[0], s2[1])
        out = a.zeros(res_shape)
        matrix_multiply_launcher(out, a, b)
        return out

    cmap = map
```

Note: `CudaOps` also needs a helper function for broadcasting shapes. Add this near the top of `cuda_ops.py` (after the imports):

```python
def _broadcast_shape(shape1, shape2):
    res = []
    for d1, d2 in zip(reversed(shape1), reversed(shape2)):
        if d1 != 1 and d2 != 1 and d1 != d2:
            raise Exception(f"Shapes {shape1} and {shape2} are not broadcastable")
        res.append(max(d1, d2))
    while len(shape1) < len(shape2):
        res.append(shape2[len(shape2) - len(shape1) - 1])
        shape1 = (1,) + shape1
    while len(shape2) < len(shape1):
        res.append(shape1[len(shape1) - len(shape2) - 1])
        shape2 = (1,) + shape2
    return tuple(reversed(res))
```

### 4.5 Update `testing.py` and `__init__.py`

The tests for CUDA operations use wrapper functions in `testing.py`. Add these to `minitorch/testing.py`:

```python
def sum_practice(a):
    """Wrapper around CUDA sum_practice that returns the inner TensorData."""
    from .cuda_ops import sum_practice as _cuda_sum_practice
    return _cuda_sum_practice(a)._tensor


def mm_practice(a, b):
    """Wrapper around matrix_multiply that returns the inner TensorData."""
    return a.f.matrix_multiply(a, b)._tensor
```

Now update `minitorch/__init__.py` to add the CUDA exports. Update the testing import to include the new wrappers, and add the `CudaOps` import:

```python
from .testing import MathTestVariable, grad_check, sum_practice, mm_practice  # UPDATED
from .cuda_ops import CudaOps                                                  # NEW
```

Your full `__init__.py` after Module 3 should look like:

```python
from .autodiff import central_difference, History
from .scalar import Scalar
from . import operators
from .tensor_data import TensorData, IndexingError, shape_broadcast
from .operators import prod
from .tensor import Tensor
from .tensor_functions import tensor, zeros, rand
from .optim import SGD
from .testing import MathTestVariable, grad_check, sum_practice, mm_practice
from .tensor_ops import SimpleBackend
from .module import Module, Parameter
from .fast_ops import *  # noqa: F401,F403      # Added in Chapter 2
from .tensor_ops import *  # noqa: F401,F403
from .cuda_ops import CudaOps                    # NEW: GPU backend
```

This enables switching between backends:

```python
# Fast CPU backend
cpu_backend = minitorch.TensorBackend(FastOps)

# GPU backend (requires CUDA)
gpu_backend = minitorch.TensorBackend(CudaOps)
```

### 4.6 Checkpoint

**Self-Assessment:**
- [ ] You can explain why tiling reduces memory access
- [ ] You understand the role of `cuda.syncthreads()`
- [ ] You can describe how threads cooperatively load shared memory
- [ ] You understand the `matrix_multiply_launcher` grid/block configuration
- [ ] `CudaOps` class wraps all CUDA kernels
- [ ] `__init__.py` exports both `FastOps` and `CudaOps`

---

## Chapter 5: Training Benchmarks

This chapter compares training performance across implementations.

![dia1](https://raw.githubusercontent.com/poridhiEng/lab-asset/2af15e5477ab00069c05de2082fee1ae03660e34/AI-Engineering/Minitorch%20Labs/Module%203/images/dia5.svg)

Summing arrays on a GPU uses a tree-based reducting pattern in shared memory, requiring explicit thread synchronizations.

### 5.1 Training Script

Create `project/run_fast_tensor.py`:

```python
import argparse
import time

import minitorch
import minitorch.datasets as datasets


def RParam(*shape, backend):
    r = 2 * (minitorch.rand(shape, backend=backend) - 0.5)
    r = r.detach()
    r.requires_grad_(True)
    return minitorch.Parameter(r)


class Linear(minitorch.Module):
    def __init__(self, in_size, out_size, backend):
        super().__init__()
        self.weights = RParam(in_size, out_size, backend=backend)
        self.bias = RParam(out_size, backend=backend)
        self.out_size = out_size

    def forward(self, x):
        batch, in_size = x.shape
        return (
            self.weights.value.view(1, in_size, self.out_size)
            * x.view(batch, in_size, 1)
        ).sum(1).view(batch, self.out_size) + self.bias.value.view(self.out_size)


class Network(minitorch.Module):
    def __init__(self, hidden, backend):
        super().__init__()
        self.layer1 = Linear(2, hidden, backend)
        self.layer2 = Linear(hidden, hidden, backend)
        self.layer3 = Linear(hidden, 1, backend)

    def forward(self, x):
        h = self.layer1.forward(x).relu()
        h = self.layer2.forward(h).relu()
        return self.layer3.forward(h).sigmoid()


def train(dataset_name, hidden_size=100, epochs=500, learning_rate=0.05, backend_name="cpu"):
    # Select backend
    if backend_name == "cpu":
        from minitorch.fast_ops import FastOps
        backend = minitorch.TensorBackend(FastOps)
    elif backend_name == "gpu":
        from minitorch.cuda_ops import CudaOps
        backend = minitorch.TensorBackend(CudaOps)
    else:
        from minitorch.tensor_ops import SimpleOps
        backend = minitorch.TensorBackend(SimpleOps)

    # Load dataset
    dataset_fn = getattr(datasets, dataset_name)
    PTS = 50
    points, labels = dataset_fn(PTS)
    N = len(points)

    # Create model
    model = Network(hidden_size, backend)
    optim = minitorch.SGD(model.parameters(), learning_rate)

    # Convert data to tensors with the chosen backend
    X = minitorch.tensor(points, backend=backend)
    y = minitorch.tensor(labels, backend=backend)

    times = []
    for epoch in range(1, epochs + 1):
        start = time.time()

        # Zero grads
        optim.zero_grad()

        # Forward
        out = model.forward(X).view(N)
        prob = (out * y) + (out - 1.0) * (y - 1.0)
        loss = -prob.log()
        (loss / N).sum().view(1).backward()
        total_loss = loss.sum().view(1)[0]

        # Update
        optim.step()

        epoch_time = time.time() - start
        times.append(epoch_time)

        # Logging
        if epoch % 10 == 0 or epoch == epochs:
            y2 = minitorch.tensor(labels, backend=backend)
            correct = int(((out.detach() > 0.5) == y2).sum()[0])
            print(
                f"Epoch {epoch:>3d} | Loss {total_loss:>8.4f} | "
                f"Correct {correct}/{N} | Time {epoch_time:.4f}s"
            )

    avg_time = sum(times[-50:]) / len(times[-50:])
    print(f"\nAvg time per epoch (last 50): {avg_time:.4f}s")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fast Tensor Training Benchmark")
    parser.add_argument("--BACKEND", type=str, default="cpu", choices=["cpu", "gpu", "simple"])
    parser.add_argument("--HIDDEN", type=int, default=100)
    parser.add_argument("--DATASET", type=str, default="simple", choices=["simple", "diag", "split", "xor"])
    parser.add_argument("--EPOCHS", type=int, default=500)
    parser.add_argument("--RATE", type=float, default=0.05)
    args = parser.parse_args()

    print(f"Training on {args.DATASET} with {args.BACKEND} backend, hidden={args.HIDDEN}")
    import traceback
    try:
        train(args.DATASET, args.HIDDEN, args.EPOCHS, args.RATE, args.BACKEND)
    except Exception as e:
        traceback.print_exc()
```

### 5.2 Expected Performance

| Configuration | Time per Epoch |
|--------------|----------------|
| Module 2 (Python) | 10-30s |
| CPU Parallel (Task 3.1-3.2) | 1-3s |
| GPU (Task 3.3-3.4) | 0.1-0.5s |

Target benchmarks:
- CPU parallel: < 2 seconds per epoch
- GPU: < 1 second per epoch

### 5.3 Test and Verify

```bash
# Run with fast CPU backend
python project/run_fast_tensor.py --BACKEND cpu --HIDDEN 100 --DATASET split

# If GPU available:
python project/run_fast_tensor.py --BACKEND gpu --HIDDEN 100 --DATASET split
```

**CPU output:**
![img2](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%203/images/img4.png?raw=true)

**GPU output(On Colab):**
![img2](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%203/images/img5.png?raw=true)

#### If the loss is not decreasing
In `minitorch/module.py` add this below `def __init__` function
```python
def update(self, new_value: Any) -> None:
        self.value = new_value
```
This updates the new values in weights and biases from backpropagation method

Update `minitorch/optim.py`
```python
if p.value.grad is not None:
        new_val = (p.value - self.lr * p.value.grad).detach()
        new_val.requires_grad_(True)
        p.update(new_val)
```

### 5.4 Checkpoint

**Self-Assessment:**
- [ ] Training completes without errors
- [ ] CPU parallel achieves target performance
- [ ] Loss decreases over epochs

---

## Epilogue: The Complete System

You have transformed slow Python tensor operations into high-performance parallel code:

| Component | File | Speedup |
|-----------|------|---------|
| Parallel map/zip/reduce | `fast_ops.py` | 6-10x |
| Direct matrix multiply | `fast_ops.py` | 10-20x |
| GPU operations | `cuda_ops.py` | 100-400x |

Verify the complete system:

```bash
pytest -v  # All tests from Modules 0-3
```
![img2](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%203/images/img1.png?raw=true)

---

## The Principles

1. **Parallelization requires independence** — Operations can only run in parallel if iterations do not depend on each other. Map and zip are fully parallel; reduce requires careful handling.

2. **Memory access dominates performance** — The arithmetic is fast; moving data is slow. Optimizations like shared memory tiling reduce memory traffic.

3. **JIT compilation eliminates Python overhead** — Numba converts Python loops to machine code, enabling performance comparable to C.

4. **GPUs need different thinking** — Thousands of simple threads vs. few complex cores. The algorithm must expose massive parallelism.

5. **Abstraction enables optimization** — Because all operations go through `tensor_map`, `tensor_zip`, and `tensor_reduce`, optimizing these three functions speeds up the entire framework.

---

## Troubleshooting

### Error: Numba compilation failed

**Cause:** Using Python features not supported by Numba.

**Solution:** Numba only supports a subset of Python. Avoid: string operations, most standard library functions, complex data structures. Use: numpy operations, basic loops, simple conditionals.

### Error: Race condition in reduce

**Cause:** Multiple threads writing to the same output location.

**Solution:** Use sequential inner loop for accumulation. Only the outer loop (over output positions) should use `prange`.

### Slow performance despite parallelization

**Cause:** Small tensor sizes or JIT compilation overhead.

**Solution:** For small tensors, parallel overhead exceeds benefit. Warmup JIT before benchmarking by calling the function once.

---

## Save Your Progress

You have completed Module 3. Commit and push your work:

```bash
git add .
git commit -m "Complete Module 3: Parallel Computing"
git push origin main
```

Verify all tests pass before pushing:

```bash
pytest -m "task3_1 or task3_2 or task3_3 or task3_4 or task3_5" -v
```

Your implementation is now saved. You can continue to Module 4 when ready.

---

## Next Steps

Your tensor operations are now fast enough for real training. In Module 4, you will:

1. Implement convolution layers for image processing
2. Build pooling and softmax operations
3. Train a CNN on MNIST to achieve >95% accuracy

The fast operations from this module enable training deep networks in reasonable time.

---

## Additional Resources

- [Numba Documentation](https://numba.readthedocs.io/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Understanding GPU Architecture](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)
