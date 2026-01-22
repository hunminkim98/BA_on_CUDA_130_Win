# CLAUDE.md - AI Assistant Guide for ba-cuda

## Project Overview

**ba-cuda** is a GPU-accelerated Bundle Adjustment library implemented in Python using PyTorch with analytical Jacobians. It optimizes camera poses for computer vision applications using the Levenberg-Marquardt algorithm with SE3 Lie group representations.

- **Version**: 0.1.0
- **License**: MIT
- **Python**: >= 3.10
- **Primary Dependencies**: PyTorch >= 2.0.0, NumPy >= 1.20.0

## Repository Structure

```
BA_on_CUDA_130_Win/
├── ba_cuda/                   # Main package
│   ├── __init__.py           # Public API exports
│   ├── optimizer.py          # Levenberg-Marquardt optimizer (main entry point)
│   ├── se3.py                # SE3 Lie group implementation
│   ├── projection.py         # 3D-to-2D projection with analytical Jacobians
│   └── loss.py               # Huber loss for robust optimization
├── tests/
│   └── test_basic.py         # Unit tests (pytest)
├── pyproject.toml            # Package configuration (setuptools)
├── README.md                 # User documentation
└── LICENSE                   # MIT License
```

## Key Components

### 1. `LevenbergMarquardtOptimizer` (optimizer.py)
The main entry point for bundle adjustment optimization.
- Configurable parameters: `max_iterations`, `abs_tolerance`, `rel_tolerance`, `initial_damping`, `huber_delta`
- Auto-detects CUDA availability
- Uses float64 precision by default for numerical stability

### 2. `SE3` (se3.py)
SE3 Lie group implementation for camera pose representation.
- **Convention**: Right perturbation (`T_new = T * exp(delta)`)
- **Delta ordering**: `[v(3), omega(3)]` (translation, rotation)
- Key methods: `from_Rt()`, `transform_from()`, `retract()`

### 3. `project_points_batch()` (projection.py)
Batched 3D-to-2D projection with analytical Jacobians.
- Supports 5-parameter distortion model: `[k1, k2, p1, p2, k3]`
- Returns projected points and Jacobians w.r.t. pose

### 4. `HuberLoss` (loss.py)
Robust loss function with IRLS (Iteratively Reweighted Least Squares) weighting.

## Development Commands

```bash
# Install in development mode
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/test_basic.py -v

# Run single test
pytest tests/test_basic.py::test_optimizer_smoke -v
```

## Code Conventions

### Mathematical Conventions
- **SE3 Right Perturbation**: `T_new = T * exp([v, omega])`
- **Delta ordering**: Translation (v) first, then rotation (omega): `[v_x, v_y, v_z, omega_x, omega_y, omega_z]`
- **Camera frame**: `p_cam = R @ p_world + t`

### Coding Style
- **Type hints**: Use Python type hints (from `typing` module)
- **Docstrings**: NumPy-style docstrings with Args/Returns sections
- **Tensor shapes**: Document shapes in comments, e.g., `# (N, 3, 4)`
- **Precision**: Default to `torch.float64` for numerical stability
- **Device handling**: Auto-detect CUDA, support CPU fallback

### Tensor Shape Conventions
```python
observations     # (N_obs, 2) - 2D image coordinates
points_3d        # (N_obs, 3) - 3D points
camera_indices   # (N_obs,) - camera index per observation
intrinsics       # (N_cams, 3, 3) - camera K matrices
distortions      # (N_cams, 5) - [k1, k2, p1, p2, k3]
poses            # (N_cams, 3, 4) - [R|t] transformation matrices
```

### Jacobian Computation
- Use **analytical Jacobians** (not autograd) for performance
- Chain rule assembly in projection pipeline
- Document Jacobian dimensions: `# (N, 2, 6)` for pose Jacobians

## Testing Guidelines

### Test Structure
- Test file: `tests/test_basic.py`
- Use pytest with descriptive test names: `test_se3_creation()`, `test_optimizer_smoke()`
- Include docstrings explaining test purpose

### Test Categories
1. **Unit tests**: Individual component testing (SE3, HuberLoss, projection)
2. **Smoke tests**: End-to-end optimizer execution
3. **Shape validation**: Assert tensor dimensions match expected

### Writing Tests
```python
def test_example():
    """Test description explaining what is being verified."""
    from ba_cuda import SomeComponent

    # Setup
    input_tensor = torch.tensor(...)

    # Execute
    result = SomeComponent(input_tensor)

    # Verify
    assert result.shape == expected_shape
    assert torch.allclose(result, expected, atol=1e-6)
```

## Common Patterns

### Device-Agnostic Code
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tensor = tensor.to(device=device, dtype=torch.float64)
```

### Batched Operations
All operations should support batch dimensions for GPU efficiency:
```python
# Good: batched matrix multiplication
result = torch.bmm(A, B)  # (batch, m, n) @ (batch, n, p)

# Good: index selection for per-observation data
batch_intrinsics = intrinsics.index_select(0, camera_indices)
```

### Numerical Safety
```python
# Prevent division by zero
z_safe = torch.clamp(z, min=1e-6)

# Small angle handling in Rodrigues formula
small_angle = (theta < 1e-8).squeeze(-1)
```

## API Usage Example

```python
import torch
from ba_cuda import LevenbergMarquardtOptimizer

# Prepare inputs (all torch.Tensor)
observations = torch.tensor(...)      # (N_obs, 2)
points_3d = torch.tensor(...)         # (N_obs, 3)
camera_indices = torch.tensor(...)    # (N_obs,)
intrinsics = torch.tensor(...)        # (N_cams, 3, 3)
distortions = torch.tensor(...)       # (N_cams, 5)
initial_poses = torch.tensor(...)     # (N_cams, 3, 4)

# Optimize
optimizer = LevenbergMarquardtOptimizer(
    max_iterations=50,
    huber_delta=1.0
)
optimized_poses, rmse = optimizer.optimize(
    observations=observations,
    points_3d=points_3d,
    camera_indices=camera_indices,
    intrinsics=intrinsics,
    distortions=distortions,
    initial_poses=initial_poses,
    ref_cam_idx=0  # Reference camera (fixed during optimization)
)
```

## Important Implementation Details

### Reference Camera Fixing
The optimizer fixes one camera (specified by `ref_cam_idx`) to resolve gauge freedom:
```python
H_damped[ref_cam_idx] = torch.eye(6) * 1e9  # Large values to fix
b[ref_cam_idx] = 0
delta[ref_cam_idx] = 0
```

### Damping Schedule
Levenberg-Marquardt adaptive damping:
- **Accept step**: `damping /= 10.0`
- **Reject step**: `damping *= 10.0`

### Convergence Criteria
- Relative tolerance: `(prev_error - new_error) / prev_error < rel_tolerance`
- Maximum iterations reached

## PyTorch Installation Note

PyTorch must be installed manually before ba-cuda (CUDA version specific):
```bash
# For CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## File Modification Guidelines

When modifying this codebase:

1. **Maintain analytical Jacobians**: Don't replace with autograd unless there's a specific reason
2. **Preserve batch dimensions**: All new functions should handle batched inputs
3. **Document tensor shapes**: Add shape comments for all tensor operations
4. **Use float64 default**: Maintain numerical precision for optimization stability
5. **Test changes**: Add/update tests in `tests/test_basic.py`
6. **Follow type hints**: Add type annotations to function signatures

## Debugging Tips

### Enable Verbose Logging
```python
import logging
logging.basicConfig(level=logging.INFO)

optimizer.optimize(..., verbose=True)
```

### Check Tensor Devices
```python
print(f"Tensor device: {tensor.device}")
print(f"Optimizer device: {optimizer.device}")
```

### Validate Jacobian Shapes
```python
uv, J = project_points_batch(poses, points_3d, intrinsics, distortions)
assert J.shape == (N, 2, 6), f"Expected (N, 2, 6), got {J.shape}"
```
