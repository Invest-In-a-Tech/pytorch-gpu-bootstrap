# gpu_diag.py
"""Verbose PyTorch/CUDA diagnostics for local environment.

This script prints details about the Python interpreter, PyTorch version,
reported CUDA build, CUDA availability, device count, current device, and
device name. Use this when the quick check in `gpu_check.py` succeeds or fails
and you need more context to troubleshoot driver/build mismatches.
"""

import sys
import torch

# Echo which Python interpreter is executing this script. This helps confirm
# you're inside the intended virtual environment (and not a system interpreter).
print('python executable:', sys.executable)

# Print the installed PyTorch version. Useful for correlating with supported
# CUDA versions and known compatibility matrices.
print('torch.__version__:', torch.__version__)

# Safely obtain the CUDA version that PyTorch was built against. Using getattr
# avoids static analysis warnings in some editors and gracefully handles cases
# where the attribute may not exist (e.g., CPU-only builds).
CUDA_VERSION = getattr(getattr(torch, "version", None), "cuda", None)
print('torch.version.cuda:', CUDA_VERSION)

# High-level availability check: returns True when a CUDA-capable device is
# accessible to this PyTorch installation (both hardware and drivers aligned).
print('torch.cuda.is_available():', torch.cuda.is_available())
try:
    # Query how many CUDA devices are visible to PyTorch. If zero, further
    # device-specific calls will be skipped.
    print('torch.cuda.device_count():', torch.cuda.device_count())
    if torch.cuda.device_count() > 0:
        # Report the index of the current CUDA device selected by PyTorch and
        # its human-readable name for quick identification.
        print('current_device:', torch.cuda.current_device())
        print('device_name:', torch.cuda.get_device_name(0))
except (RuntimeError, OSError) as e:
    # Narrowly catch common runtime/OS errors that can occur during CUDA
    # probing (e.g., missing drivers, invalid device state) and surface a
    # concise, actionable message without hiding unrelated exceptions.
    print('cuda probe error:', e)
