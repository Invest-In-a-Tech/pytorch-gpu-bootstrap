# gpu_check.py
"""Check PyTorch GPU availability and print basic GPU/CUDA details.

This module is intentionally small and defensive: it avoids static
attribute access that Pylance/Pylint may warn about and narrows
exception handlers to common runtime errors from CUDA operations.
"""

import torch

# 1. Check if PyTorch can access the GPU
is_available = torch.cuda.is_available()
print(f"GPU is available: {is_available}")

# 2. If it is, provide more details
if is_available:
    # Print the CUDA version PyTorch was built with
    # Safely get the CUDA version PyTorch was built with (avoids static analysis warnings)
    CUDA_VERSION = getattr(getattr(torch, "version", None), "cuda", None)
    if CUDA_VERSION:
        print(f"PyTorch CUDA version: {CUDA_VERSION}")
    else:
        print("PyTorch CUDA version: unknown (attribute not present in runtime stubs)")

    # Print the name of the current GPU (guarded in case of unexpected errors)
    try:
        gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
        print(f"GPU Name: {gpu_name}")
    except (RuntimeError, OSError) as e:
        print(f"Could not get GPU name: {e}")

    # Create a test tensor and move it to the GPU
    print("\nTesting tensor allocation on GPU...")
    try:
        x = torch.rand(5, 3).to("cuda")
        print("Test tensor successfully created on GPU:")
        print(x)
    except (RuntimeError, OSError) as e:
        print(f"An error occurred during tensor test: {e}")
