"""Testing utilities for MiniTorch."""

def assert_close(a: float, b: float, eps: float = 1e-2):
    """Assert two floats are close within tolerance."""
    assert abs(a - b) < eps, f"Values not close: {a} vs {b}"

from minitorch.operators import map, zipWith, reduce, mul, add

# # Dot product of two vectors
# def dot(a, b):
#     return reduce(add, 0)(zipWith(mul)(a, b))

# print(dot([1, 2, 3], [4, 5, 6]))

from minitorch.datasets import simple

def simple_classifier(x: float, y: float) -> int:
    """Manual classifier for simple dataset."""
    return 1 if x >= 0.5 else 0

# Test accuracy
X, y_true = simple(1000)
correct = sum(1 for (x, y), label in zip(X, y_true)
              if simple_classifier(x, y) == label)
accuracy = correct / len(X)
print(f"Accuracy: {accuracy:.2%}")