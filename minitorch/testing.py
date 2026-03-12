"""Testing utilities for MiniTorch."""

def assert_close(a: float, b: float, eps: float = 1e-2):
    """Assert two floats are close within tolerance."""
    assert abs(a - b) < eps, f"Values not close: {a} vs {b}"

from minitorch.operators import map, zipWith, reduce, mul, add

# # Dot product of two vectors
# def dot(a, b):
#     return reduce(add, 0)(zipWith(mul)(a, b))

# print(dot([1, 2, 3], [4, 5, 6]))

# from minitorch.datasets import simple

# def simple_classifier(x: float, y: float) -> int:
#     """Manual classifier for simple dataset."""
#     return 1 if x >= 0.5 else 0

# # Test accuracy
# X, y_true = simple(1000)
# correct = sum(1 for (x, y), label in zip(X, y_true)
#               if simple_classifier(x, y) == label)
# accuracy = correct / len(X)
# print(f"Accuracy: {accuracy:.2%}")

# import math
# from minitorch.autodiff import central_difference

# def exp_func(x):
#     return math.exp(x)

# # True derivative of e^x at x=1 is e^1 ≈ 2.718
# true_derivative = math.e

# for eps in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
#     approx = central_difference(exp_func, 1.0, epsilon=eps)
#     error = abs(approx - true_derivative)
#     print(f"epsilon={eps:.0e}: approx={approx:.10f}, error={error:.2e}")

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