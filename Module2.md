# Module 2 - Tensors

## Introduction

![dia1](https://raw.githubusercontent.com/poridhiEng/lab-asset/6d9e48d36c0fd2c9b9509b80665b3155ec6b8851/AI-Engineering/Minitorch%20Labs/Module%202/images/mod2.drawio%20(1).svg)

This lab implements multi-dimensional arrays (tensors) that replace scalar-by-scalar computation with batch operations. You will build tensor indexing, broadcasting, higher-order tensor operations, and tensor autodifferentiation.

By the end, you will have a tensor system that processes entire batches of data simultaneously — the foundation for efficient neural network training.

**Prerequisites:** Completion of Module 1, understanding of array indexing, Python classes.

---

## The Minitorch Journey: Module 2 of 5

![progress](https://raw.githubusercontent.com/poridhiEng/lab-asset/6d9e48d36c0fd2c9b9509b80665b3155ec6b8851/AI-Engineering/Minitorch%20Labs/Module%202/images/progress2.drawio.svg)

You are building **Minitorch**, a complete deep learning framework. In Modules 0 and 1, you built:

- **Mathematical operators** (`mul`, `sigmoid`, `relu`) — the atomic computations
- **Higher-order functions** (`map`, `reduce`, `zipWith`) — patterns for composing operations
- **Module system** (`Module`, `Parameter`) — organizing parameters hierarchically
- **Scalar autodiff** (`Scalar`, `ScalarFunction`, `backpropagate`) — automatic gradient computation

| Module | Focus | Status |
|--------|-------|--------|
| **0** | Foundations | Completed |
| **1** | Autodifferentiation | Completed |
| **2** (This Lab) | Tensors | In Progress |
| **3** | Parallel Computing | Pending |
| **4** | Deep Learning | Pending |

This module transforms your scalar-based autodiff into a tensor-based system. The `Scalar` class becomes `Tensor`. The `ScalarFunction` pattern becomes `Function` for tensors. The backpropagation algorithm works identically — now operating on arrays of gradients instead of single derivatives.

---

## Learning Objectives

By the end of this lab, you will be able to:

1. Implement tensor indexing using strides and memory positions
2. Apply broadcasting rules to combine tensors of different shapes
3. Build higher-order tensor operations (`tensor_map`, `tensor_zip`, `tensor_reduce`)
4. Implement backward functions for tensor autodifferentiation
5. Train a neural network using batch tensor operations

---

## Prologue: The Challenge

In Module 1, you built autodiff for scalar values. Training a simple 4-parameter model works — you can compute gradients and update weights. But consider training on real data:

```python
# With scalars (Module 1 approach)
for image in dataset:          # 10,000 images
    for pixel in image:        # 784 pixels each (28x28)
        for weight in layer:   # thousands of weights
            # Scalar operations, one at a time...
```

This nested loop approach is impossibly slow. Each scalar operation creates a Python object, stores history, and executes individually. Training would take days instead of minutes.

Consider what happens when you call `loss.backward()` in PyTorch with a batch of 64 images:

1. The forward pass processes all 64 images simultaneously
2. Intermediate activations are stored as multi-dimensional arrays
3. The backward pass computes 64 gradients at once
4. Weight updates aggregate all 64 contributions

Tensors enable this batch processing. A tensor is a multi-dimensional array that groups many numbers together. Instead of 784 scalar operations per image, you perform a single tensor operation that processes all pixels at once. Instead of iterating over 64 images, you process the entire batch in one forward pass.

The patterns you learned in Module 0 (`map`, `zipWith`, `reduce`) translate directly to tensors:

- **map** applies a function element-wise across an entire tensor
- **zip** combines two tensors element-by-element
- **reduce** aggregates along a dimension

The autodiff patterns from Module 1 also translate:

- **forward** records tensor operations in the computation graph
- **backward** propagates gradients through tensor operations
- **chain rule** combines gradients, now operating on arrays

By the end of this lab, you will have replaced scalar operations with tensor operations — the same computations, but orders of magnitude faster.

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
pip install numpy
```

Verify Modules 0 and 1 are working:

```bash
pytest -v
```

All tests from previous modules should pass.

Create the new files for Module 2:

```bash
touch minitorch/tensor_data.py
touch minitorch/tensor_ops.py
touch minitorch/tensor.py
touch minitorch/tensor_functions.py
touch tests/test_tensor.py
touch tests/test_tensor_data.py
touch tests/tensor_strategies.py
touch tests/strategies.py
```

Update `tests/conftest.py` to add new markers:

```python
def pytest_configure(config):
    # Module 0 markers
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
    # Module 2 markers
    config.addinivalue_line("markers", "task2_1: Task 2.1 tensor indexing")
    config.addinivalue_line("markers", "task2_2: Task 2.2 broadcasting")
    config.addinivalue_line("markers", "task2_3: Task 2.3 tensor operations")
    config.addinivalue_line("markers", "task2_4: Task 2.4 tensor autodiff")
    config.addinivalue_line("markers", "task2_5: Task 2.5 tensor training")
```

Update `tests/test_tensor.py`
```python
from typing import Callable, Iterable, List, Tuple

import pytest
from hypothesis import given
from hypothesis.strategies import DataObject, data, lists, permutations

from minitorch import MathTestVariable, Tensor, grad_check, tensor

from .strategies import assert_close, small_floats
from .tensor_strategies import shaped_tensors, tensors

one_arg, two_arg, red_arg = MathTestVariable._comp_testing()


@given(lists(small_floats, min_size=1))
def test_create(t1: List[float]) -> None:
    "Test the ability to create an index a 1D Tensor"
    t2 = tensor(t1)
    for i in range(len(t1)):
        assert t1[i] == t2[i]


@given(tensors())
@pytest.mark.task2_3
@pytest.mark.parametrize("fn", one_arg)
def test_one_args(
    fn: Tuple[str, Callable[[float], float], Callable[[Tensor], Tensor]], t1: Tensor
) -> None:
    "Test one-arg functions compared to floats"
    name, base_fn, tensor_fn = fn
    t2 = tensor_fn(t1)
    for ind in t2._tensor.indices():
        assert_close(t2[ind], base_fn(t1[ind]))


@given(shaped_tensors(2))
@pytest.mark.task2_3
@pytest.mark.parametrize("fn", two_arg)
def test_two_args(
    fn: Tuple[str, Callable[[float, float], float], Callable[[Tensor, Tensor], Tensor]],
    ts: Tuple[Tensor, Tensor],
) -> None:
    name, base_fn, tensor_fn = fn
    t1, t2 = ts
    t3 = tensor_fn(t1, t2)
    for ind in t3._tensor.indices():
        assert_close(t3[ind], base_fn(t1[ind], t2[ind]))


@given(tensors())
@pytest.mark.task2_4
@pytest.mark.parametrize("fn", one_arg)
def test_one_derivative(
    fn: Tuple[str, Callable[[float], float], Callable[[Tensor], Tensor]], t1: Tensor
) -> None:
    "Test the gradient of a one-arg tensor function"
    name, _, tensor_fn = fn
    grad_check(tensor_fn, t1)


@given(data(), tensors())
@pytest.mark.task2_4
def test_permute(data: DataObject, t1: Tensor) -> None:
    "Test the permute function"
    permutation = data.draw(permutations(range(len(t1.shape))))

    def permute(a: Tensor) -> Tensor:
        return a.permute(*permutation)

    grad_check(permute, t1)


def test_grad_size() -> None:
    "Test the size of the gradient (from @WannaFy)"
    a = tensor([1], requires_grad=True)
    b = tensor([[1, 1]], requires_grad=True)

    c = (a * b).sum()

    c.backward()
    assert c.shape == (1,)
    assert a.grad is not None
    assert b.grad is not None
    assert a.shape == a.grad.shape
    assert b.shape == b.grad.shape


@given(tensors())
@pytest.mark.task2_4
@pytest.mark.parametrize("fn", red_arg)
def test_grad_reduce(
    fn: Tuple[str, Callable[[Iterable[float]], float], Callable[[Tensor], Tensor]],
    t1: Tensor,
) -> None:
    "Test the grad of a tensor reduce"
    name, _, tensor_fn = fn
    grad_check(tensor_fn, t1)


@given(shaped_tensors(2))
@pytest.mark.task2_4
@pytest.mark.parametrize("fn", two_arg)
def test_two_grad(
    fn: Tuple[str, Callable[[float, float], float], Callable[[Tensor, Tensor], Tensor]],
    ts: Tuple[Tensor, Tensor],
) -> None:
    name, _, tensor_fn = fn
    t1, t2 = ts
    grad_check(tensor_fn, t1, t2)


@given(shaped_tensors(2))
@pytest.mark.task2_4
@pytest.mark.parametrize("fn", two_arg)
def test_two_grad_broadcast(
    fn: Tuple[str, Callable[[float, float], float], Callable[[Tensor, Tensor], Tensor]],
    ts: Tuple[Tensor, Tensor],
) -> None:
    "Test the grad of a two argument function"
    name, base_fn, tensor_fn = fn
    t1, t2 = ts
    grad_check(tensor_fn, t1, t2)

    # broadcast check
    grad_check(tensor_fn, t1.sum(0), t2)
    grad_check(tensor_fn, t1, t2.sum(0))


def test_fromlist() -> None:
    "Test longer from list conversion"
    t = tensor([[2, 3, 4], [4, 5, 7]])
    assert t.shape == (2, 3)
    t = tensor([[[2, 3, 4], [4, 5, 7]]])
    assert t.shape == (1, 2, 3)


def test_view() -> None:
    "Test view"
    t = tensor([[2, 3, 4], [4, 5, 7]])
    assert t.shape == (2, 3)
    t2 = t.view(6)
    assert t2.shape == (6,)
    t2 = t2.view(1, 6)
    assert t2.shape == (1, 6)
    t2 = t2.view(6, 1)
    assert t2.shape == (6, 1)
    t2 = t2.view(2, 3)
    assert t.is_close(t2).all().item() == 1.0


@given(tensors())
def test_back_view(t1: Tensor) -> None:
    "Test the graident of view"

    def view(a: Tensor) -> Tensor:
        a = a.contiguous()
        return a.view(a.size)

    grad_check(view, t1)


@pytest.mark.xfail
def test_permute_view() -> None:
    t = tensor([[2, 3, 4], [4, 5, 7]])
    assert t.shape == (2, 3)
    t2 = t.permute(1, 0)
    t2.view(6)


@pytest.mark.xfail
def test_index() -> None:
    t = tensor([[2, 3, 4], [4, 5, 7]])
    assert t.shape == (2, 3)
    t[50, 2]


def test_fromnumpy() -> None:
    t = tensor([[2, 3, 4], [4, 5, 7]])
    print(t)
    assert t.shape == (2, 3)
    n = t.to_numpy()
    t2 = tensor(n.tolist())
    for ind in t._tensor.indices():
        assert t[ind] == t2[ind]


# Student Submitted Tests


@pytest.mark.task2_3
def test_reduce_forward_one_dim() -> None:
    # shape (3, 2)
    t = tensor([[2, 3], [4, 6], [5, 7]])

    # here 0 means to reduce the 0th dim, 3 -> nothing
    t_summed = t.sum(0)

    # shape (2)
    t_sum_expected = tensor([[11, 16]])
    assert t_summed.is_close(t_sum_expected).all().item()


@pytest.mark.task2_3
def test_reduce_forward_one_dim_2() -> None:
    # shape (3, 2)
    t = tensor([[2, 3], [4, 6], [5, 7]])

    # here 1 means reduce the 1st dim, 2 -> nothing
    t_summed_2 = t.sum(1)

    # shape (3)
    t_sum_2_expected = tensor([[5], [10], [12]])
    assert t_summed_2.is_close(t_sum_2_expected).all().item()


@pytest.mark.task2_3
def test_reduce_forward_all_dims() -> None:
    # shape (3, 2)
    t = tensor([[2, 3], [4, 6], [5, 7]])

    # reduce all dims, (3 -> 1, 2 -> 1)
    t_summed_all = t.sum()

    # shape (1, 1)
    t_summed_all_expected = tensor([27])

    assert_close(t_summed_all[0], t_summed_all_expected[0])
```

`tests/test_tensor_data.py`
```python
import pytest
from hypothesis import given
from hypothesis.strategies import DataObject, data

import minitorch
from minitorch import TensorData

from .tensor_strategies import indices, tensor_data

# ## Tasks 2.1

# Check basic properties of layout and strides.


@pytest.mark.task2_1
def test_layout() -> None:
    "Test basis properties of layout and strides"
    data = [0] * 3 * 5
    tensor_data = minitorch.TensorData(data, (3, 5), (5, 1))

    assert tensor_data.is_contiguous()
    assert tensor_data.shape == (3, 5)
    assert tensor_data.index((1, 0)) == 5
    assert tensor_data.index((1, 2)) == 7

    tensor_data = minitorch.TensorData(data, (5, 3), (1, 5))
    assert tensor_data.shape == (5, 3)
    assert not tensor_data.is_contiguous()

    data = [0] * 4 * 2 * 2
    tensor_data = minitorch.TensorData(data, (4, 2, 2))
    assert tensor_data.strides == (4, 2, 1)


@pytest.mark.xfail
def test_layout_bad() -> None:
    "Test basis properties of layout and strides"
    data = [0] * 3 * 5
    minitorch.TensorData(data, (3, 5), (6,))


@pytest.mark.task2_1
@given(tensor_data())
def test_enumeration(tensor_data: TensorData) -> None:
    "Test enumeration of tensor_datas."
    indices = list(tensor_data.indices())

    # Check that enough positions are enumerated.
    assert len(indices) == tensor_data.size

    # Check that enough positions are enumerated only once.
    assert len(set(tensor_data.indices())) == len(indices)

    # Check that all indices are within the shape.
    for ind in tensor_data.indices():
        for i, p in enumerate(ind):
            assert p >= 0 and p < tensor_data.shape[i]


@pytest.mark.task2_1
@given(tensor_data())
def test_index(tensor_data: TensorData) -> None:
    "Test enumeration of tensor_data."
    # Check that all indices are within the size.
    for ind in tensor_data.indices():
        pos = tensor_data.index(ind)
        assert pos >= 0 and pos < tensor_data.size

    base = [0] * tensor_data.dims
    with pytest.raises(minitorch.IndexingError):
        base[0] = -1
        tensor_data.index(tuple(base))

    if tensor_data.dims > 1:
        with pytest.raises(minitorch.IndexingError):
            base = [0] * (tensor_data.dims - 1)
            tensor_data.index(tuple(base))


@pytest.mark.task2_1
@given(data())
def test_permute(data: DataObject) -> None:
    td = data.draw(tensor_data())
    ind = data.draw(indices(td))
    td_rev = td.permute(*list(reversed(range(td.dims))))
    assert td.index(ind) == td_rev.index(tuple(reversed(ind)))

    td2 = td_rev.permute(*list(reversed(range(td_rev.dims))))
    assert td.index(ind) == td2.index(ind)


# ## Tasks 2.2

# Check basic properties of broadcasting.


@pytest.mark.task2_2
def test_shape_broadcast() -> None:
    c = minitorch.shape_broadcast((1,), (5, 5))
    assert c == (5, 5)

    c = minitorch.shape_broadcast((5, 5), (1,))
    assert c == (5, 5)

    c = minitorch.shape_broadcast((1, 5, 5), (5, 5))
    assert c == (1, 5, 5)

    c = minitorch.shape_broadcast((5, 1, 5, 1), (1, 5, 1, 5))
    assert c == (5, 5, 5, 5)

    with pytest.raises(minitorch.IndexingError):
        c = minitorch.shape_broadcast((5, 7, 5, 1), (1, 5, 1, 5))
        print(c)

    with pytest.raises(minitorch.IndexingError):
        c = minitorch.shape_broadcast((5, 2), (5,))
        print(c)

    c = minitorch.shape_broadcast((2, 5), (5,))
    assert c == (2, 5)


@given(tensor_data())
def test_string(tensor_data: TensorData) -> None:
    tensor_data.to_string()
```

`tests/tensor_strategies.py`
```python
from __future__ import annotations
from typing import List, Optional

from hypothesis import settings
from hypothesis.strategies import (
    DrawFn,
    SearchStrategy,
    composite,
    floats,
    integers,
    lists,
    permutations,
)

import minitorch
from minitorch import TensorData
from minitorch.tensor_data import UserIndex, UserShape

from .strategies import small_ints

settings.register_profile("ci", deadline=None)
settings.load_profile("ci")


@composite
def vals(draw: DrawFn, size: int, number: SearchStrategy[float]) -> Tensor:
    pts = draw(
        lists(
            number,
            min_size=size,
            max_size=size,
        )
    )
    return minitorch.tensor(pts)


@composite
def shapes(draw: DrawFn) -> minitorch.UserShape:
    lsize = draw(lists(small_ints, min_size=1, max_size=4))
    return tuple(lsize)


@composite
def tensor_data(
    draw: DrawFn,
    numbers: SearchStrategy[float] = floats(),
    shape: Optional[UserShape] = None,
) -> TensorData:
    if shape is None:
        shape = draw(shapes())
    size = int(minitorch.prod(shape))
    data = draw(lists(numbers, min_size=size, max_size=size))
    permute: List[int] = draw(permutations(range(len(shape))))
    permute_shape = tuple([shape[i] for i in permute])
    z = sorted(enumerate(permute), key=lambda a: a[1])
    reverse_permute = [a[0] for a in z]
    td = minitorch.TensorData(data, permute_shape)
    ret = td.permute(*reverse_permute)
    assert ret.shape[0] == shape[0]
    return ret


@composite
def indices(draw: DrawFn, layout: Tensor) -> UserIndex:
    return tuple((draw(integers(min_value=0, max_value=s - 1)) for s in layout.shape))


@composite
def tensors(
    draw: DrawFn,
    numbers: SearchStrategy[float] = floats(
        allow_nan=False, min_value=-100, max_value=100
    ),
    backend: Optional[TensorBackend] = None,
    shape: Optional[UserShape] = None,
) -> Tensor:
    backend = minitorch.SimpleBackend if backend is None else backend
    td = draw(tensor_data(numbers, shape=shape))
    return minitorch.Tensor(td, backend=backend)


@composite
def shaped_tensors(
    draw: DrawFn,
    n: int,
    numbers: SearchStrategy[float] = floats(
        allow_nan=False, min_value=-100, max_value=100
    ),
    backend: Optional[TensorBackend] = None,
) -> List[Tensor]:
    backend = minitorch.SimpleBackend if backend is None else backend
    td = draw(tensor_data(numbers))
    values = []
    for i in range(n):
        data = draw(lists(numbers, min_size=td.size, max_size=td.size))
        values.append(
            minitorch.Tensor(
                minitorch.TensorData(data, td.shape, td.strides), backend=backend
            )
        )
    return values


@composite
def matmul_tensors(
    draw: DrawFn,
    numbers: SearchStrategy[float] = floats(
        allow_nan=False, min_value=-100, max_value=100
    ),
) -> List[Tensor]:

    i, j, k = [draw(integers(min_value=1, max_value=10)) for _ in range(3)]

    l1 = (i, j)
    l2 = (j, k)
    values = []
    for shape in [l1, l2]:
        size = int(minitorch.prod(shape))
        data = draw(lists(numbers, min_size=size, max_size=size))
        values.append(minitorch.Tensor(minitorch.TensorData(data, shape)))
    return values


def assert_close_tensor(a: Tensor, b: Tensor) -> None:
    if a.is_close(b).all().item() != 1.0:
        assert False, (
            "Tensors are not close \n x.shape=%s \n x=%s \n y.shape=%s \n y=%s \n Diff=%s %s"
            % (a.shape, a, b.shape, b, a - b, a.is_close(b))
        )
```

`tests/strategies.py`
```python
from hypothesis import settings
from hypothesis.strategies import floats, integers

import minitorch

settings.register_profile("ci", deadline=None)
settings.load_profile("ci")


small_ints = integers(min_value=1, max_value=3)
small_floats = floats(min_value=-100, max_value=100, allow_nan=False)
med_ints = integers(min_value=1, max_value=20)


def assert_close(a: float, b: float) -> None:
    assert minitorch.operators.is_close(a, b), "Failure x=%f y=%f" % (a, b)
```


### Project Structure After Module 2

```
minitorch-module0/
├── minitorch/
│   ├── __init__.py
│   ├── operators.py         # Module 0: Mathematical primitives
│   ├── module.py            # Module 0: Parameter management
│   ├── testing.py           # Module 0: Test utilities
│   ├── datasets.py          # Module 0: Dataset generators
│   ├── autodiff.py          # Module 1: Core autodiff utilities
│   ├── scalar.py            # Module 1: Scalar class
│   ├── scalar_functions.py  # Module 1: Differentiable scalar operations
│   ├── tensor_data.py       # NEW: Tensor storage, strides, indexing
│   ├── tensor_ops.py        # NEW: tensor_map, tensor_zip, tensor_reduce
│   ├── tensor.py            # NEW: Tensor class with history tracking
│   └── tensor_functions.py  # NEW: Differentiable tensor operations
├── tests/
│   ├── conftest.py          # Test configuration (updated)
│   ├── test_operators.py    # Module 0 tests
│   ├── test_module.py       # Module 0 tests
│   ├── test_autodiff.py     # Module 1 tests
│   ├── test_scalar.py       # Module 1 tests
│   ├── test_tensor_data.py  # NEW: Tests for indexing, strides
│   ├── test_tensor.py       # NEW: Tests for tensor operations
│   └── tensor_strategies.py # NEW: Hypothesis strategies for tensors
└── ...
```

---

## Chapter 1: Tensor Data and Indexing

![dia2](https://raw.githubusercontent.com/poridhiEng/lab-asset/6d9e48d36c0fd2c9b9509b80665b3155ec6b8851/AI-Engineering/Minitorch%20Labs/Module%202/images/mod2.1.drawio.svg)

![dia3](https://raw.githubusercontent.com/poridhiEng/lab-asset/6d9e48d36c0fd2c9b9509b80665b3155ec6b8851/AI-Engineering/Minitorch%20Labs/Module%202/images/mod2.2.drawio.svg)

Multi-dimensional arrays require mapping between user-friendly indices like `tensor[i, j, k]` and actual memory positions. This chapter implements the indexing system that makes tensors work.

### 1.1 What You Will Build

![dia3](https://raw.githubusercontent.com/poridhiEng/lab-asset/6d9e48d36c0fd2c9b9509b80665b3155ec6b8851/AI-Engineering/Minitorch%20Labs/Module%202/images/mod2.3.drawio.svg)


You will implement three core functions in `tensor_data.py`:

| Function | Purpose |
|----------|---------|
| `index_to_position` | Convert multi-dimensional index to memory position |
| `to_index` | Convert ordinal position to multi-dimensional index |
| `TensorData.permute` | Reorder tensor dimensions without copying data |

These functions form the foundation for all tensor operations.

### 1.2 Think First: Strides and Memory Layout

Tensors store data in a 1-dimensional array called **storage**. The **strides** tuple tells us how to map multi-dimensional indices to positions in this flat storage.

**Question 1:** For a 3x4 matrix stored row-major (standard C order), what are the strides?

<details>
<summary>Click to review</summary>

The strides are `(4, 1)`.

- Moving one step in dimension 0 (changing row) requires jumping 4 positions in storage
- Moving one step in dimension 1 (changing column) requires jumping 1 position

For index `[i, j]`, the position in storage is: `i * 4 + j * 1`

</details>

**Question 2:** For a tensor with shape `(2, 3, 4)` and contiguous layout, what are the strides?

<details>
<summary>Click to review</summary>

The strides are `(12, 4, 1)`.

- Dimension 2 (innermost): stride 1
- Dimension 1: stride 4 (size of dimension 2)
- Dimension 0: stride 12 (4 * 3, product of dimensions 1 and 2)

For index `[i, j, k]`, position is: `i * 12 + j * 4 + k * 1`

</details>

**Question 3:** A 5x2 matrix has strides `(1, 5)` instead of the contiguous `(2, 1)`. What does this represent?

<details>
<summary>Click to review</summary>

This represents a column-major (Fortran-style) layout, or equivalently, a transposed view of the data.

- Moving one row (dimension 0) jumps 1 position
- Moving one column (dimension 1) jumps 5 positions

The same storage can represent different tensor views by changing strides. This is how `permute` works without copying data.

</details>

### 1.3 Implementation

Create `minitorch/tensor_data.py` with the following structure. Complete the functions marked with `# TODO`:

```python
from __future__ import annotations
from typing import Iterable, Optional, Sequence, Tuple, Union
import numpy as np
import numpy.typing as npt
from numpy import array, float64

MAX_DIMS = 32

class IndexingError(RuntimeError):
    """Exception raised for indexing errors."""
    pass

# Type aliases for clarity
Storage = npt.NDArray[np.float64]
OutIndex = npt.NDArray[np.int32]
Index = npt.NDArray[np.int32]
Shape = npt.NDArray[np.int32]
Strides = npt.NDArray[np.int32]
UserIndex = Sequence[int]
UserShape = Sequence[int]
UserStrides = Sequence[int]


def index_to_position(index: Index, strides: Strides) -> int:
    """
    Convert a multidimensional tensor index into a single-dimensional
    position in storage based on strides.

    Args:
        index: index tuple of ints (as numpy array)
        strides: tensor strides (as numpy array)

    Returns:
        Position in storage
    """
    # TODO: Implement for Task 2.1
    # Hint: The position is the dot product of index and strides
    # Example: index=[1, 2], strides=[4, 1] -> position = 1*4 + 2*1 = 6
    position = ___  # Q1: What operation combines index and strides?
    return ___      # Q2: Return type should be int


def to_index(ordinal: int, shape: Shape, out_index: OutIndex) -> None:
    """
    Convert an ordinal (flat position 0...size-1) to a multi-dimensional
    index in the given shape.

    This is the inverse mapping: given position in enumeration order,
    produce the corresponding index.

    Args:
        ordinal: ordinal position to convert
        shape: tensor shape
        out_index: output array to fill with index values

    Returns:
        None (modifies out_index in place)
    """
    # TODO: Implement for Task 2.1
    # Hint: Work from the last dimension to the first
    # Use modulo and integer division
    # Example: ordinal=5, shape=(2,3) -> out_index=[1, 2]
    #   5 % 3 = 2 (last index)
    #   5 // 3 = 1 (remaining ordinal for next dimension)

    cur_ord = ordinal
    for i in range(len(shape) - 1, -1, -1):
        out_index[i] = ___  # Q3: What operation gives the index for dimension i?
        cur_ord = ___       # Q4: How do you get the remaining ordinal?
```

**Hints:**
- Q1: Use a loop or numpy's dot product
- Q2: Convert to Python int with `int()`
- Q3: `cur_ord % shape[i]`
- Q4: `cur_ord // shape[i]`

Now implement the `permute` method in the `TensorData` class:

```python
class TensorData:
    _storage: Storage
    _strides: Strides
    _shape: Shape
    strides: UserStrides
    shape: UserShape
    dims: int

    def __init__(
        self,
        storage: Union[Sequence[float], Storage],
        shape: UserShape,
        strides: Optional[UserStrides] = None,
    ):
        if isinstance(storage, np.ndarray):
            self._storage = storage
        else:
            self._storage = array(storage, dtype=float64)

        if strides is None:
            strides = strides_from_shape(shape)

        assert isinstance(strides, tuple), "Strides must be tuple"
        assert isinstance(shape, tuple), "Shape must be tuple"
        if len(strides) != len(shape):
            raise IndexingError(f"Len of strides {strides} must match {shape}.")

        self._strides = array(strides)
        self._shape = array(shape)
        self.strides = strides
        self.dims = len(strides)
        self.size = int(prod(shape))
        self.shape = shape
        assert len(self._storage) == self.size

    def permute(self, *order: int) -> TensorData:
        """
        Permute the dimensions of the tensor.

        Args:
            *order: a permutation of the dimensions

        Returns:
            New TensorData with the same storage and a new dimension order.
        """
        assert list(sorted(order)) == list(range(len(self.shape))), \
            f"Must give a position to each dimension. Shape: {self.shape} Order: {order}"

        # TODO: Implement for Task 2.1
        # Hint: Reorder both shape and strides according to order
        # The storage stays the same - only the view changes

        new_shape = tuple(___)   # Q5: Reorder shape by order
        new_strides = tuple(___) # Q6: Reorder strides by order

        return TensorData(self._storage, new_shape, new_strides)
```

**Hints:**
- Q5: `self.shape[o] for o in order`
- Q6: `self.strides[o] for o in order`

<details>
<summary>Click to see complete solution</summary>

```python
def index_to_position(index: Index, strides: Strides) -> int:
    """Convert multidimensional index to storage position."""
    position = 0
    for i, s in zip(index, strides):
        position += i * s
    return int(position)


def to_index(ordinal: int, shape: Shape, out_index: OutIndex) -> None:
    """Convert ordinal to multidimensional index."""
    cur_ord = ordinal
    for i in range(len(shape) - 1, -1, -1):
        out_index[i] = cur_ord % shape[i]
        cur_ord = cur_ord // shape[i]


# In TensorData class:
def permute(self, *order: int) -> TensorData:
    """Permute tensor dimensions."""
    assert list(sorted(order)) == list(range(len(self.shape)))

    new_shape = tuple(self.shape[o] for o in order)
    new_strides = tuple(self.strides[o] for o in order)

    return TensorData(self._storage, new_shape, new_strides)
```

**Explanation:**

- `index_to_position`: The position formula is `sum(index[i] * strides[i])`. This computes the linear offset in storage for any multi-dimensional index.

- `to_index`: Working backwards from the last dimension, use modulo to extract each index component and integer division to get the remaining ordinal.

- `permute`: Reorder both shape and strides by the given order. The storage remains unchanged — only the interpretation changes.

</details>

### 1.4 Understanding the Code

**Matching Exercise:** Match each scenario to its result.

| Scenario | Result (A-D) |
|----------|--------------|
| Shape (3, 4), contiguous strides | ___ |
| Shape (4, 3), strides (1, 4) | ___ |
| Permute (3, 4) tensor with order (1, 0) | ___ |
| index_to_position([1, 2], (4, 1)) | ___ |

**Options:**
- A: Strides become (1, 3), shape becomes (4, 3)
- B: Strides are (4, 1)
- C: Column-major layout (transpose of B)
- D: Position 6

<details>
<summary>Click to verify</summary>

| Scenario | Answer |
|----------|--------|
| Shape (3, 4), contiguous strides | B |
| Shape (4, 3), strides (1, 4) | C |
| Permute (3, 4) tensor with order (1, 0) | A |
| index_to_position([1, 2], (4, 1)) | D |

</details>

### Update `minitorch/__init__.py`
```python
from .tensor_data import TensorData, IndexingError, shape_broadcast
from .operators import prod
from .tensor import Tensor
from .tensor_functions import tensor
from .testing import MathTestVariable, grad_check
from .tensor_ops import SimpleBackend
from .module import Module, Parameter
```

### 1.5 Test and Verify

**Predict:** What will `to_index(7, (2, 4), out)` put in `out`?

<details>
<summary>Click to verify</summary>

`out = [1, 3]`

- 7 % 4 = 3 (index for dimension 1)
- 7 // 4 = 1 (remaining ordinal)
- 1 % 2 = 1 (index for dimension 0)

So position 7 in a 2x4 matrix corresponds to row 1, column 3.

</details>

Run the tests:

```bash
pytest -m task2_1 -v
```

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%202/images/img1.png?raw=true)

### 1.6 Checkpoint

**Self-Assessment:**
- [ ] `index_to_position` correctly computes storage positions
- [ ] `to_index` correctly converts ordinals to indices
- [ ] `permute` reorders dimensions without copying storage
- [ ] You can explain why strides enable efficient transpose

### 1.7 Experiment: Stride Manipulation

Try these experiments to understand strides:

```python
from minitorch.tensor_data import TensorData, index_to_position, to_index
import numpy as np

# Create a 2x3 tensor
storage = [1, 2, 3, 4, 5, 6]
td = TensorData(storage, (2, 3))

# Experiment 1: Verify strides
print(f"Shape: {td.shape}, Strides: {td.strides}")
# Expected: Shape: (2, 3), Strides: (3, 1)

# Experiment 2: Access element [1, 2]
pos = index_to_position(np.array([1, 2]), np.array([3, 1]))
print(f"Position of [1, 2]: {pos}")
print(f"Value: {storage[pos]}")
# Expected: Position 5, Value 6

# Experiment 3: Transpose without copying
td_transposed = td.permute(1, 0)
print(f"Transposed shape: {td_transposed.shape}")
print(f"Transposed strides: {td_transposed.strides}")
# Expected: Shape (3, 2), Strides (1, 3)
# Notice: Same storage, different interpretation
```

**Question:** After permute, what is the storage position of `td_transposed[2, 1]`?

<details>
<summary>Click to verify</summary>

Position = 2 * 1 + 1 * 3 = 5

The element at `[2, 1]` in the transposed tensor is the same as `[1, 2]` in the original — both map to storage position 5.

</details>

---

## Chapter 2: Broadcasting

Broadcasting enables operations between tensors of different shapes without copying data. This chapter implements the rules that make `(3, 4) + (4,)` work correctly.

![dia](https://raw.githubusercontent.com/poridhiEng/lab-asset/6d9e48d36c0fd2c9b9509b80665b3155ec6b8851/AI-Engineering/Minitorch%20Labs/Module%202/images/mod2.4.drawio.svg)

### 2.1 What You Will Build

You will implement two functions:

| Function | Purpose |
|----------|---------|
| `shape_broadcast` | Compute the output shape when combining two tensors |
| `broadcast_index` | Map indices from the output shape to input shapes |

### 2.2 Think First: Broadcasting Rules

**Rule 1:** Dimensions of size 1 can be "stretched" to match any size.
**Rule 2:** Missing dimensions are treated as size 1 (prepended on the left).
**Rule 3:** Dimensions must either match exactly or one of them must be 1.

**Question 1:** Can shapes `(3, 1)` and `(1, 4)` broadcast? What is the result?

<details>
<summary>Click to review</summary>

Yes, they broadcast to `(3, 4)`.

- Dimension 0: 3 vs 1 → result is 3 (1 stretches to 3)
- Dimension 1: 1 vs 4 → result is 4 (1 stretches to 4)

</details>

**Question 2:** Can shapes `(3, 2)` and `(4, 2)` broadcast?

<details>
<summary>Click to review</summary>

No, they cannot broadcast.

- Dimension 0: 3 vs 4 → neither is 1, and they differ
- This raises an `IndexingError`

</details>

**Question 3:** What is the broadcast shape of `(2, 1, 4)` and `(3, 1)`?

<details>
<summary>Click to review</summary>

The broadcast shape is `(2, 3, 4)`.

First, align dimensions from the right by prepending 1s:
- `(2, 1, 4)` stays as is
- `(3, 1)` becomes `(1, 3, 1)` conceptually

Then compare:
- Dimension 0: 2 vs 1 → 2
- Dimension 1: 1 vs 3 → 3
- Dimension 2: 4 vs 1 → 4

</details>

### 2.3 Implementation

Add these functions to `tensor_data.py`:

```python
def shape_broadcast(shape1: UserShape, shape2: UserShape) -> UserShape:
    """
    Broadcast two shapes to create a new union shape.

    Args:
        shape1: first shape
        shape2: second shape

    Returns:
        broadcasted shape

    Raises:
        IndexingError: if shapes cannot broadcast
    """
    # TODO: Implement for Task 2.2
    # Hint: Work from the right side of both shapes
    # At each position, take the max of the two dimensions
    # But raise an error if neither is 1 and they differ

    result = []
    len1, len2 = len(shape1), len(shape2)
    max_len = max(len1, len2)

    for i in range(max_len):
        # Get dimension from each shape (or 1 if beyond the shape)
        d1 = shape1[len1 - 1 - i] if i < len1 else ___  # Q1: Default value?
        d2 = shape2[len2 - 1 - i] if i < len2 else ___  # Q2: Default value?

        if d1 == d2:
            result.append(___)  # Q3: Both equal
        elif d1 == 1:
            result.append(___)  # Q4: d1 is 1, so stretch to d2
        elif d2 == 1:
            result.append(___)  # Q5: d2 is 1, so stretch to d1
        else:
            raise IndexingError(f"Cannot broadcast shapes {shape1} and {shape2}")

    return tuple(reversed(result))


def broadcast_index(
    big_index: Index,
    big_shape: Shape,
    shape: Shape,
    out_index: OutIndex
) -> None:
    """
    Convert a big_index into big_shape to a smaller out_index into shape
    following broadcasting rules.

    If the shape dimension is 1, the index for that dimension should be 0.
    If the shape has fewer dimensions, ignore leading dimensions of big_index.

    Args:
        big_index: multidimensional index of bigger tensor
        big_shape: shape of bigger tensor
        shape: shape of smaller tensor
        out_index: output array to fill

    Returns:
        None (modifies out_index in place)
    """
    # TODO: Implement for Task 2.2
    # Hint: Align dimensions from the right
    # For each dimension in shape:
    #   - If shape[i] == 1, out_index[i] = 0 (broadcast dimension)
    #   - Otherwise, out_index[i] = big_index[corresponding position]

    offset = len(big_shape) - len(shape)

    for i in range(len(shape)):
        if shape[i] == 1:
            out_index[i] = ___  # Q6: Broadcast dimension
        else:
            out_index[i] = ___  # Q7: Copy from big_index


```

**Hints:**
- Q1, Q2: `1` (missing dimensions treated as 1)
- Q3: `d1` (or `d2`, they're equal)
- Q4: `d2`
- Q5: `d1`
- Q6: `0`
- Q7: `big_index[i + offset]`

<details>
<summary>Click to see complete solution</summary>

```python
def shape_broadcast(shape1: UserShape, shape2: UserShape) -> UserShape:
    """Broadcast two shapes to create a new union shape."""
    result = []
    len1, len2 = len(shape1), len(shape2)
    max_len = max(len1, len2)

    for i in range(max_len):
        d1 = shape1[len1 - 1 - i] if i < len1 else 1
        d2 = shape2[len2 - 1 - i] if i < len2 else 1

        if d1 == d2:
            result.append(d1)
        elif d1 == 1:
            result.append(d2)
        elif d2 == 1:
            result.append(d1)
        else:
            raise IndexingError(f"Cannot broadcast shapes {shape1} and {shape2}")

    return tuple(reversed(result))


def broadcast_index(
    big_index: Index,
    big_shape: Shape,
    shape: Shape,
    out_index: OutIndex
) -> None:
    """Convert index from broadcasted shape to original shape."""
    offset = len(big_shape) - len(shape)

    for i in range(len(shape)):
        if shape[i] == 1:
            out_index[i] = 0
        else:
            out_index[i] = big_index[i + offset]
```

**Explanation:**

- `shape_broadcast`: Works from right to left (innermost to outermost dimensions). At each position, takes the maximum of the two dimensions, but only if at least one is 1. Raises an error for incompatible shapes.

- `broadcast_index`: When a tensor with shape `(1,)` is broadcast to `(3,)`, the index always maps to position 0 in the original tensor. The offset handles cases where shapes have different numbers of dimensions.

</details>

### 2.4 Understanding the Code

**Scenario:** You add a bias vector of shape `(4,)` to a batch of shape `(32, 4)`.

**Question:** What is the broadcast shape? When computing the output at index `[15, 2]`, what index is used for the bias?

<details>
<summary>Click to review</summary>

Broadcast shape: `(32, 4)`

For the bias (shape `(4,)`):
- offset = 2 - 1 = 1
- Dimension 0 of bias corresponds to dimension 1 of big_index
- Index `[15, 2]` maps to bias index `[2]`

The same bias value at position 2 is added to every row.

</details>

### 2.5 Test and Verify

```bash
pytest -m task2_2 -v
```

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%202/images/img2.png?raw=true)

### 2.6 Checkpoint

**Self-Assessment:**
- [ ] `shape_broadcast` correctly computes output shapes
- [ ] `shape_broadcast` raises `IndexingError` for incompatible shapes
- [ ] `broadcast_index` correctly maps indices for size-1 dimensions
- [ ] You can explain why broadcasting avoids copying data

### 2.7 Experiment: Broadcasting in Action

```python
from minitorch.tensor_data import shape_broadcast, broadcast_index
import numpy as np

# Experiment 1: Shape computation
print(shape_broadcast((3, 1), (1, 4)))  # Expected: (3, 4)
print(shape_broadcast((2, 3, 4), (4,))) # Expected: (2, 3, 4)

# Experiment 2: Try invalid broadcast
try:
    shape_broadcast((3, 2), (4, 2))
except Exception as e:
    print(f"Error: {e}")  # Expected: IndexingError

# Experiment 3: Index mapping
big_index = np.array([1, 2, 3])
out_index = np.array([0, 0])
broadcast_index(big_index, np.array([2, 3, 4]), np.array([1, 4]), out_index)
print(f"Mapped index: {out_index}")  # Expected: [0, 3]
```

---

## Chapter 3: Tensor Operations

With indexing and broadcasting in place, you can now implement the higher-order functions that power all tensor computations: `tensor_map`, `tensor_zip`, and `tensor_reduce`.

![dia](https://raw.githubusercontent.com/poridhiEng/lab-asset/6d9e48d36c0fd2c9b9509b80665b3155ec6b8851/AI-Engineering/Minitorch%20Labs/Module%202/images/MOD2.5.drawio.svg)

### 3.1 What You Will Build

You will implement three higher-order functions in `tensor_ops.py`:

| Function | Module 0 Analog | Purpose |
|----------|-----------------|---------|
| `tensor_map` | `map` | Apply function element-wise to one tensor |
| `tensor_zip` | `zipWith` | Apply function element-wise to two tensors |
| `tensor_reduce` | `reduce` | Aggregate along a dimension |

You will also implement forward methods for tensor functions in `tensor_functions.py`.

### 3.2 Think First: From Scalars to Tensors

In Module 0, you implemented:

```python
def map(fn):
    def apply(ls):
        return [fn(x) for x in ls]
    return apply
```

For tensors, the logic is similar but handles:
- Multi-dimensional iteration
- Different strides for input and output
- Broadcasting (input may be smaller than output)

**Question 1:** If you apply `sigmoid` to a (3, 4) tensor, what shape is the output?

<details>
<summary>Click to review</summary>

The output is also (3, 4). Map preserves shape — it applies the function to each element independently.

</details>

**Question 2:** For `tensor_zip`, if you add tensors of shape (3, 1) and (1, 4), what is the output shape?

<details>
<summary>Click to review</summary>

The output is (3, 4) due to broadcasting. Each element of the output combines one element from each input according to broadcast rules.

</details>

**Question 3:** If you sum a (3, 4) tensor along dimension 1, what is the output shape?

<details>
<summary>Click to review</summary>

The output is (3, 1). Reduction along dimension 1 collapses that dimension to size 1, leaving the other dimensions unchanged.

</details>

### 3.3 Implementation

Create `minitorch/tensor_ops.py`:

```python
from __future__ import annotations
from typing import Callable, Optional, Type
import numpy as np

from .tensor_data import (
    MAX_DIMS,
    broadcast_index,
    index_to_position,
    shape_broadcast,
    to_index,
    Index, Shape, Storage, Strides,
)

def tensor_map(
    fn: Callable[[float], float]
) -> Callable[[Storage, Shape, Strides, Storage, Shape, Strides], None]:
    """
    Low-level implementation of tensor map between tensors with
    possibly different strides.

    Args:
        fn: function from float to float to apply

    Returns:
        Tensor map function
    """
    def _map(
        out: Storage,
        out_shape: Shape,
        out_strides: Strides,
        in_storage: Storage,
        in_shape: Shape,
        in_strides: Strides,
    ) -> None:
        # TODO: Implement for Task 2.3
        # For each position in output:
        #   1. Convert position to output index
        #   2. Map output index to input index (handle broadcasting)
        #   3. Get input value, apply fn, store in output

        out_index = np.zeros(MAX_DIMS, dtype=np.int32)
        in_index = np.zeros(MAX_DIMS, dtype=np.int32)

        for i in range(int(np.prod(out_shape))):
            # Step 1: Get output index
            to_index(i, out_shape, out_index)

            # Step 2: Map to input index (handles broadcasting)
            broadcast_index(___, ___, ___, in_index)  # Q1: What arguments?

            # Step 3: Get positions and apply function
            out_pos = index_to_position(out_index, out_strides)
            in_pos = index_to_position(___, ___)  # Q2: What index and strides?

            out[out_pos] = fn(___)  # Q3: What value to transform?

    return _map


def tensor_zip(
    fn: Callable[[float, float], float]
) -> Callable[[Storage, Shape, Strides, Storage, Shape, Strides, Storage, Shape, Strides], None]:
    """
    Low-level implementation of tensor zip between tensors with
    possibly different strides.

    Args:
        fn: function from two floats to float

    Returns:
        Tensor zip function
    """
    def _zip(
        out: Storage,
        out_shape: Shape,
        out_strides: Strides,
        a_storage: Storage,
        a_shape: Shape,
        a_strides: Strides,
        b_storage: Storage,
        b_shape: Shape,
        b_strides: Strides,
    ) -> None:
        # TODO: Implement for Task 2.3
        # Similar to map, but get values from two inputs

        out_index = np.zeros(MAX_DIMS, dtype=np.int32)
        a_index = np.zeros(MAX_DIMS, dtype=np.int32)
        b_index = np.zeros(MAX_DIMS, dtype=np.int32)

        for i in range(int(np.prod(out_shape))):
            to_index(i, out_shape, out_index)

            # Map to both input indices
            broadcast_index(out_index, out_shape, a_shape, a_index)
            broadcast_index(out_index, out_shape, b_shape, b_index)

            out_pos = index_to_position(out_index, out_strides)
            a_pos = index_to_position(a_index[:len(a_shape)], a_strides)
            b_pos = index_to_position(b_index[:len(b_shape)], b_strides)

            out[out_pos] = fn(___, ___)  # Q4: What two values?

    return _zip


def tensor_reduce(
    fn: Callable[[float, float], float]
) -> Callable[[Storage, Shape, Strides, Storage, Shape, Strides, int], None]:
    """
    Low-level implementation of tensor reduce.

    The output shape is the same as input except reduce_dim is size 1.

    Args:
        fn: reduction function (e.g., add, mul)

    Returns:
        Tensor reduce function
    """
    def _reduce(
        out: Storage,
        out_shape: Shape,
        out_strides: Strides,
        a_storage: Storage,
        a_shape: Shape,
        a_strides: Strides,
        reduce_dim: int,
    ) -> None:
        # TODO: Implement for Task 2.3
        # For each output position:
        #   Iterate over the reduce dimension
        #   Accumulate using fn

        out_index = np.zeros(MAX_DIMS, dtype=np.int32)
        a_index = np.zeros(MAX_DIMS, dtype=np.int32)

        for i in range(int(np.prod(out_shape))):
            to_index(i, out_shape, out_index)
            out_pos = index_to_position(out_index, out_strides)

            # Copy output index to a_index
            for j in range(len(out_shape)):
                a_index[j] = out_index[j]

            # Iterate over reduce dimension
            for j in range(a_shape[reduce_dim]):
                a_index[reduce_dim] = ___  # Q5: What index value?
                a_pos = index_to_position(a_index[:len(a_shape)], a_strides)
                out[out_pos] = fn(___, ___)  # Q6: Accumulate how?

    return _reduce
```

**Hints:**
- Q1: `out_index, out_shape, in_shape, in_index`
- Q2: `in_index[:len(in_shape)], in_strides`
- Q3: `in_storage[in_pos]`
- Q4: `a_storage[a_pos], b_storage[b_pos]`
- Q5: `j`
- Q6: `out[out_pos], a_storage[a_pos]`

<details>
<summary>Click to see complete solution</summary>

```python
def tensor_map(fn):
    """Higher-order tensor map."""
    def _map(out, out_shape, out_strides, in_storage, in_shape, in_strides):
        out_index = np.zeros(MAX_DIMS, dtype=np.int32)
        in_index = np.zeros(MAX_DIMS, dtype=np.int32)

        for i in range(int(np.prod(out_shape))):
            to_index(i, out_shape, out_index)
            broadcast_index(out_index, out_shape, in_shape, in_index)

            out_pos = index_to_position(out_index, out_strides)
            in_pos = index_to_position(in_index[:len(in_shape)], in_strides)

            out[out_pos] = fn(in_storage[in_pos])

    return _map


def tensor_zip(fn):
    """Higher-order tensor zip."""
    def _zip(out, out_shape, out_strides,
             a_storage, a_shape, a_strides,
             b_storage, b_shape, b_strides):
        out_index = np.zeros(MAX_DIMS, dtype=np.int32)
        a_index = np.zeros(MAX_DIMS, dtype=np.int32)
        b_index = np.zeros(MAX_DIMS, dtype=np.int32)

        for i in range(int(np.prod(out_shape))):
            to_index(i, out_shape, out_index)
            broadcast_index(out_index, out_shape, a_shape, a_index)
            broadcast_index(out_index, out_shape, b_shape, b_index)

            out_pos = index_to_position(out_index, out_strides)
            a_pos = index_to_position(a_index[:len(a_shape)], a_strides)
            b_pos = index_to_position(b_index[:len(b_shape)], b_strides)

            out[out_pos] = fn(a_storage[a_pos], b_storage[b_pos])

    return _zip


def tensor_reduce(fn):
    """Higher-order tensor reduce."""
    def _reduce(out, out_shape, out_strides,
                a_storage, a_shape, a_strides, reduce_dim):
        out_index = np.zeros(MAX_DIMS, dtype=np.int32)
        a_index = np.zeros(MAX_DIMS, dtype=np.int32)

        for i in range(int(np.prod(out_shape))):
            to_index(i, out_shape, out_index)
            out_pos = index_to_position(out_index, out_strides)

            for j in range(len(out_shape)):
                a_index[j] = out_index[j]

            for j in range(a_shape[reduce_dim]):
                a_index[reduce_dim] = j
                a_pos = index_to_position(a_index[:len(a_shape)], a_strides)
                out[out_pos] = fn(out[out_pos], a_storage[a_pos])

    return _reduce
```

</details>

### 3.4 Tensor Functions: Forward Pass

Now implement the forward methods in `tensor_functions.py`. These use the tensor operations you just built:

```python
class Mul(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        ctx.save_for_backward(___, ___)  # Q1: What to save?
        return a.f.mul_zip(___, ___)     # Q2: What tensors to multiply?

class Sigmoid(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        out = t1.f.sigmoid_map(___)  # Q3: What tensor?
        ctx.save_for_backward(___)   # Q4: Save what for backward?
        return out

class ReLU(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        ctx.save_for_backward(___)   # Q5: Save input for backward
        return t1.f.relu_map(___)    # Q6: Apply relu to what?

class Log(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        ctx.save_for_backward(___)
        return t1.f.log_map(t1)

class Exp(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        out = t1.f.exp_map(t1)
        ctx.save_for_backward(___)  # Q7: Save output for efficient backward
        return out

class LT(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        return a.f.lt_zip(a, b)

class EQ(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        return a.f.eq_zip(a, b)

class IsClose(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        return a.f.is_close_zip(a, b)

class Permute(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, order: Tensor) -> Tensor:
        # TODO: Implement for Task 2.3
        ctx.save_for_backward(order)
        order_list = [int(order[i]) for i in range(order.size)]
        return a._new(a._tensor.permute(*order_list))
```

**Hints:**
- Q1: `a, b` (needed for backward)
- Q2: `a, b`
- Q3: `t1`
- Q4: `out` (sigmoid derivative uses output: sig * (1 - sig))
- Q5: `t1`
- Q6: `t1`
- Q7: `out` (exp derivative is exp itself)

<details>
<summary>Click to see complete solution</summary>

```python
class Mul(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        ctx.save_for_backward(a, b)
        return a.f.mul_zip(a, b)

class Sigmoid(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        out = t1.f.sigmoid_map(t1)
        ctx.save_for_backward(out)
        return out

class ReLU(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        ctx.save_for_backward(t1)
        return t1.f.relu_map(t1)

class Log(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        ctx.save_for_backward(t1)
        return t1.f.log_map(t1)

class Exp(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        out = t1.f.exp_map(t1)
        ctx.save_for_backward(out)
        return out

class LT(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        return a.f.lt_zip(a, b)

class EQ(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        return a.f.eq_zip(a, b)

class IsClose(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        return a.f.is_close_zip(a, b)

class Permute(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, order: Tensor) -> Tensor:
        ctx.save_for_backward(order)
        order_list = [int(order[i]) for i in range(order.size)]
        return a._new(a._tensor.permute(*order_list))
```

</details>

### 3.5 Test and Verify

```bash
pytest -m task2_3 -v
```

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%202/images/img3.png?raw=true)

### 3.6 Checkpoint

**Self-Assessment:**
- [ ] `tensor_map` applies functions element-wise with broadcasting
- [ ] `tensor_zip` combines two tensors with broadcasting
- [ ] `tensor_reduce` aggregates along specified dimensions
- [ ] All tensor function forward methods work correctly

---

## Chapter 4: Tensor Autodiff

With forward operations complete, you now implement backward functions to compute gradients through tensor operations.

### 4.1 What You Will Build

You will implement backward methods for all tensor functions, enabling automatic gradient computation on multi-dimensional arrays.

### 4.2 Think First: Gradients as Tensors

In Module 1, `backward` received a single `d_output` (derivative of loss with respect to output). For tensors, `grad_output` is a tensor of the same shape as the output.

**Question 1:** If `y = sigmoid(x)` where x has shape (3, 4), what shape is the gradient of x?

<details>
<summary>Click to review</summary>

The gradient has shape (3, 4), matching x. Each element of the gradient tells how much the loss changes when that element of x changes.

</details>

**Question 2:** For `y = x.sum()` where x has shape (3, 4), y is a scalar. What shape is the gradient that flows back to x?

<details>
<summary>Click to review</summary>

The gradient has shape (3, 4). The sum contributes equally from all elements, so the gradient is all ones (broadcast from the scalar grad_output).

</details>

**Question 3:** For `y = a * b` where a has shape (3, 1) and b has shape (1, 4), the output y has shape (3, 4). What shapes are the gradients for a and b?

<details>
<summary>Click to review</summary>

- Gradient for a: shape (3, 1) — must match a's shape
- Gradient for b: shape (1, 4) — must match b's shape

The full (3, 4) gradient is reduced (summed) along the broadcast dimensions.

</details>

### 4.3 Implementation

Implement backward methods in `tensor_functions.py`:

```python
class Mul(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        # TODO: Implement for Task 2.4
        # d(a*b)/da = b, d(a*b)/db = a
        a, b = ctx.saved_values
        return (
            grad_output.f.mul_zip(___, ___),  # Q1: Gradient for a
            grad_output.f.mul_zip(___, ___)   # Q2: Gradient for b
        )


class Sigmoid(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        # TODO: Implement for Task 2.4
        # d(sigmoid)/dx = sigmoid * (1 - sigmoid)
        (out,) = ctx.saved_values  # We saved the output
        # Compute sigmoid * (1 - sigmoid) * grad_output
        one = out.zeros(out.shape)
        one._tensor._storage[:] = 1.0

        # sig_deriv = out * (1 - out)
        one_minus_out = one.f.add_zip(___, out.f.neg_map(___))  # Q3: 1 - out
        sig_deriv = out.f.mul_zip(___, ___)  # Q4: out * (1 - out)

        return grad_output.f.mul_zip(grad_output, sig_deriv)


class ReLU(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        # TODO: Implement for Task 2.4
        # d(relu)/dx = 1 if x > 0 else 0
        (t1,) = ctx.saved_values
        return grad_output.f.relu_back_zip(___, ___)  # Q5: Use relu_back


class Log(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        # TODO: Implement for Task 2.4
        # d(log)/dx = 1/x
        (t1,) = ctx.saved_values
        return grad_output.f.log_back_zip(___, ___)  # Q6: Use log_back


class Exp(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        # TODO: Implement for Task 2.4
        # d(exp)/dx = exp(x) = out
        (out,) = ctx.saved_values
        return grad_output.f.mul_zip(___, ___)  # Q7: grad * exp(x)


class LT(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        # TODO: Implement for Task 2.4
        # Comparison has no gradient (return zeros)
        zeros_a = grad_output.zeros(grad_output.shape)
        zeros_b = grad_output.zeros(grad_output.shape)
        return zeros_a, zeros_b


class EQ(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        # TODO: Implement for Task 2.4
        zeros_a = grad_output.zeros(grad_output.shape)
        zeros_b = grad_output.zeros(grad_output.shape)
        return zeros_a, zeros_b


class Permute(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        # TODO: Implement for Task 2.4
        # Reverse the permutation
        (order,) = ctx.saved_values
        order_list = [int(order[i]) for i in range(order.size)]

        # Compute inverse permutation
        inv_order = [0] * len(order_list)
        for i, o in enumerate(order_list):
            inv_order[o] = i

        return grad_output._new(grad_output._tensor.permute(*inv_order)), 0.0
```

**Hints:**
- Q1: `grad_output, b`
- Q2: `grad_output, a`
- Q3: `one, out`
- Q4: `out, one_minus_out`
- Q5: `t1, grad_output`
- Q6: `t1, grad_output`
- Q7: `grad_output, out`

<details>
<summary>Click to see complete solution</summary>

```python
class Mul(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        a, b = ctx.saved_values
        return (
            grad_output.f.mul_zip(grad_output, b),
            grad_output.f.mul_zip(grad_output, a)
        )


class Sigmoid(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        (out,) = ctx.saved_values
        one = out.zeros(out.shape)
        one._tensor._storage[:] = 1.0
        one_minus_out = one.f.add_zip(one, out.f.neg_map(out))
        sig_deriv = out.f.mul_zip(out, one_minus_out)
        return grad_output.f.mul_zip(grad_output, sig_deriv)


class ReLU(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        (t1,) = ctx.saved_values
        return grad_output.f.relu_back_zip(t1, grad_output)


class Log(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        (t1,) = ctx.saved_values
        return grad_output.f.log_back_zip(t1, grad_output)


class Exp(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        (out,) = ctx.saved_values
        return grad_output.f.mul_zip(grad_output, out)


class LT(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        zeros_a = grad_output.zeros(grad_output.shape)
        zeros_b = grad_output.zeros(grad_output.shape)
        return zeros_a, zeros_b


class EQ(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        zeros_a = grad_output.zeros(grad_output.shape)
        zeros_b = grad_output.zeros(grad_output.shape)
        return zeros_a, zeros_b


class Permute(Function):
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        (order,) = ctx.saved_values
        order_list = [int(order[i]) for i in range(order.size)]
        inv_order = [0] * len(order_list)
        for i, o in enumerate(order_list):
            inv_order[o] = i
        return grad_output._new(grad_output._tensor.permute(*inv_order)), 0.0
```

</details>

### 4.4 Test and Verify

```bash
pytest -m task2_4 -v
```

![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%202/images/img4.png?raw=true)

The tests use gradient checking — numerically verifying that your backward implementations match the forward behavior.

### 4.5 Checkpoint

**Self-Assessment:**
- [ ] Mul backward correctly computes gradients for both inputs
- [ ] Sigmoid backward uses the efficient sigmoid * (1 - sigmoid) formula
- [ ] ReLU backward correctly zeroes gradients where input was negative
- [ ] Permute backward reverses the dimension reordering

---

## Chapter 5: Training with Tensors

You now have a complete tensor autodiff system. This chapter verifies it works end-to-end by training a neural network.

### 5.1 What You Will Build

You will implement a training script that:
1. Creates a 3-layer neural network using tensors
2. Processes batches of data simultaneously
3. Computes gradients via backpropagation
4. Updates weights using gradient descent

### 5.2 Think First: Batch Processing

**Question:** In Module 1, you processed one sample at a time. With tensors, how does batch processing change the computation?

<details>
<summary>Click to review</summary>

With batches:
- Input shape: `(batch_size, input_features)` instead of `(input_features,)`
- Each layer processes all samples simultaneously
- Loss is averaged over the batch
- Gradients aggregate contributions from all samples

A batch of 64 samples requires the same number of Python operations as 1 sample — the heavy computation happens in the tensor operations.

</details>

### 5.3 Implementation

Create `project/run_tensor.py`:

```python
import minitorch
from minitorch import tensor, Tensor

# Network architecture: 2 -> hidden -> hidden -> 1

class TensorNetwork(minitorch.Module):
    def __init__(self, hidden_size: int = 10):
        super().__init__()
        # Layer 1: input (2) -> hidden
        self.layer1_weights = self.add_parameter(
            "layer1_weights",
            minitorch.rand((2, hidden_size), requires_grad=True)
        )
        self.layer1_bias = self.add_parameter(
            "layer1_bias",
            minitorch.rand((hidden_size,), requires_grad=True)
        )

        # Layer 2: hidden -> hidden
        self.layer2_weights = self.add_parameter(
            "layer2_weights",
            minitorch.rand((hidden_size, hidden_size), requires_grad=True)
        )
        self.layer2_bias = self.add_parameter(
            "layer2_bias",
            minitorch.rand((hidden_size,), requires_grad=True)
        )

        # Layer 3: hidden -> output (1)
        self.layer3_weights = self.add_parameter(
            "layer3_weights",
            minitorch.rand((hidden_size, 1), requires_grad=True)
        )
        self.layer3_bias = self.add_parameter(
            "layer3_bias",
            minitorch.rand((1,), requires_grad=True)
        )

    def forward(self, x: Tensor) -> Tensor:
        # x shape: (batch_size, 2)

        # Layer 1: linear + relu
        # TODO: Implement forward pass
        h1 = ___  # Q1: x @ weights + bias, then relu

        # Layer 2: linear + relu
        h2 = ___  # Q2: h1 @ weights + bias, then relu

        # Layer 3: linear + sigmoid
        out = ___  # Q3: h2 @ weights + bias, then sigmoid

        return out


def train(dataset, epochs=500, learning_rate=0.05, hidden_size=10):
    model = TensorNetwork(hidden_size)

    # Convert dataset to tensors
    X = tensor([[p[0], p[1]] for p in dataset.X])
    y = tensor([[p] for p in dataset.y])

    for epoch in range(epochs):
        # Forward pass
        model.train()
        out = model.forward(X)

        # Loss: mean squared error
        loss = ((out - y) ** 2).sum() / len(dataset.X)

        # Backward pass
        loss.backward()

        # Update weights
        for p in model.parameters():
            if p.value.grad is not None:
                p.update(p.value - learning_rate * p.value.grad)

        # Zero gradients
        model.zero_grad_()

        if epoch % 50 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    return model
```

### 5.4 Test and Verify

Run training on a dataset:

```bash
python project/run_tensor.py
```

Compare training time with Module 1's scalar implementation. Tensor operations should be noticeably faster, especially on larger datasets.

### 5.5 Checkpoint

**Self-Assessment:**
- [ ] Training script runs without errors
- [ ] Loss decreases over epochs
- [ ] Model achieves reasonable accuracy on test data
- [ ] Training is faster than scalar-based Module 1

---

## Epilogue: The Complete System

You have built a tensor-based autodifferentiation system:

| Component | File | Purpose |
|-----------|------|---------|
| Indexing | `tensor_data.py` | Strides, positions, permute |
| Broadcasting | `tensor_data.py` | Shape combination, index mapping |
| Operations | `tensor_ops.py` | tensor_map, tensor_zip, tensor_reduce |
| Autodiff | `tensor_functions.py` | Forward and backward for all operations |
| Tensor class | `tensor.py` | User-facing API with history tracking |

Verify the complete system:

```bash
pytest -v  # All tests from Modules 0, 1, and 2
```

---

## The Principles

1. **Strides enable views without copying** — Transpose, permute, and reshape operations change the interpretation of data without moving it in memory.

2. **Broadcasting avoids memory waste** — Instead of replicating data to match shapes, broadcast rules specify how to interpret smaller tensors during operations.

3. **Higher-order functions generalize** — The `map`, `zip`, `reduce` pattern from Module 0 scales directly to tensors, handling any shape and stride combination.

4. **Gradients match input shapes** — The backward pass produces gradients with the same shape as inputs, enabling the same optimizer code regardless of tensor dimensions.

5. **Batch processing amortizes overhead** — Python function calls are expensive. Processing many samples per call makes tensor operations efficient despite Python's overhead.

---

## Troubleshooting

### Error: IndexingError in broadcast

**Cause:** Attempting to broadcast incompatible shapes.

**Solution:** Verify shapes are compatible. Remember: dimensions must match exactly or one must be 1.

### Error: Strides mismatch

**Cause:** Creating TensorData with mismatched shape and strides lengths.

**Solution:** Ensure `len(strides) == len(shape)`.

### Error: Gradient shape mismatch

**Cause:** Backward function returns gradient with wrong shape.

**Solution:** Gradient must match the shape of the corresponding input tensor.

### Slow training

**Cause:** Using Python loops instead of tensor operations.

**Solution:** Replace explicit loops with tensor operations. For example, use `.sum()` instead of looping and adding.

---

## Save Your Progress

You have completed Module 2. Commit and push your work:

```bash
git add .
git commit -m "Complete Module 2: Tensors"
git push origin main
```

Verify all tests pass before pushing:

```bash
pytest -m "task2_1 or task2_2 or task2_3 or task2_4 or task2_5" -v
```
![img](https://github.com/poridhiEng/lab-asset/blob/main/AI-Engineering/Minitorch%20Labs/Module%202/images/img5.png?raw=true)

Your implementation is now saved. You can continue to Module 3 when ready.

---

## Next Steps

Your tensor system works but is still limited by Python speed. In Module 3, you will:

1. Parallelize tensor operations using Numba for CPU
2. Learn GPU programming concepts with CUDA
3. Achieve 10-100x speedups on matrix operations

The same tensor operations you built here will be reimplemented as fast parallel versions.

---

## Additional Resources

- [NumPy Broadcasting Documentation](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [PyTorch Tensor Tutorial](https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
- [Memory Layout in NumPy](https://numpy.org/doc/stable/reference/arrays.ndarray.html#internal-memory-layout-of-an-ndarray)
