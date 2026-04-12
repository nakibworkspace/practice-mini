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
UserIndex = Sequence[int]  # type: ignore
UserShape = Sequence[int]
UserStrides = Sequence[int]

def shape_broadcast(shape1: UserShape, shape2: UserShape) -> Tuple[int, ...]:
    """Broadcast two shapes to a common shape."""
    n = max(len(shape1), len(shape2))
    shape1 = (1,) * (n - len(shape1)) + tuple(shape1)
    shape2 = (1,) * (n - len(shape2)) + tuple(shape2)

    result = []
    for a, b in zip(shape1, shape2):
        if a == b:
            result.append(a)
        elif a == 1:
            result.append(b)
        elif b == 1:
            result.append(a)
        else:
            raise IndexingError("Cannot broadcast shapes")
    return tuple(result)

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


class TensorData:
    _storage: Storage
    _strides: Strides
    _shape: Shape
    strides: UserStrides
    shape: UserShape
    dims: int

    @staticmethod
    def shape_broadcast(shape1: UserShape, shape2: UserShape) -> Tuple[int, ...]:
        """Broadcast two shapes to a common shape."""
        return shape_broadcast(shape1, shape2)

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
        """Permute tensor dimensions."""
        assert list(sorted(order)) == list(range(len(self.shape)))

        new_shape = tuple(self.shape[o] for o in order)
        new_strides = tuple(self.strides[o] for o in order)

        return TensorData(self._storage, new_shape, new_strides)
