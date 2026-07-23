# tests/test_engine.py
# --------------------
# Unit test suite verifying mathematical correctness of forward evaluation and gradient backprop.

import math
import sys
from pathlib import Path

# Add project root directory to sys.path so 'autograd' package can be imported from anywhere
sys.path.insert(0, str(Path(__file__).parent.parent))

from autograd.engine import Value

def test_scalar_forward():
    """
    Tests forward numerical value evaluation for simple math operations.
    Expression: L = (a * b + c) * f
    """
    a = Value(2.0, label='a')
    b = Value(-3.0, label='b')
    c = Value(10.0, label='c')
    e = a * b                # 2.0 * -3.0 = -6.0
    d = e + c                # -6.0 + 10.0 = 4.0
    f = Value(-2.0, label='f')
    L = d * f                # 4.0 * -2.0 = -8.0
    
    # Verify expected numerical value matches calculation
    assert math.isclose(L.data, -8.0), f"Expected -8.0, got {L.data}"
    print("✓ test_scalar_forward passed")

def test_autograd_gradients():
    """
    Tests autograd gradient computation against analytical calculus derivatives.
    Function: f(x, y) = x^2 * y + y^3
    Partial derivatives:
      df/dx = 2 * x * y
      df/dy = x^2 + 3 * y^2
    """
    x = Value(3.0)
    y = Value(2.0)
    f = (x**2) * y + (y**3)
    
    # Trigger autograd reverse pass
    f.backward()
    
    # Calculate exact theoretical derivatives using Calculus
    expected_df_dx = 2 * 3.0 * 2.0         # 12.0
    expected_df_dy = (3.0**2) + 3 * (2.0**2) # 9 + 12 = 21.0
    
    # Compare autograd gradients with exact theoretical partial derivatives
    assert math.isclose(x.grad, expected_df_dx), f"Expected df/dx={expected_df_dx}, got {x.grad}"
    assert math.isclose(y.grad, expected_df_dy), f"Expected df/dy={expected_df_dy}, got {y.grad}"
    print("✓ test_autograd_gradients passed")

def test_gradient_accumulation():
    """
    Tests gradient accumulation when a variable is reused in multiple graph paths.
    Function: f(a) = a + a + a * a
    Derivative: df/da = 1 + 1 + 2*a = 2 + 2*a
    """
    a = Value(4.0)
    f = a + a + a * a
    f.backward()
    
    expected_grad = 2.0 + 2.0 * 4.0 # 10.0
    assert math.isclose(a.grad, expected_grad), f"Expected grad 10.0, got {a.grad}"
    print("✓ test_gradient_accumulation passed")

# Entry point execution block
if __name__ == "__main__":
    test_scalar_forward()
    test_autograd_gradients()
    test_gradient_accumulation()
    print("\nAll engine unit tests passed successfully! ✨")
