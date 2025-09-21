# Project Overview

## pytorch-gpu-bootstrap

A tiny, reusable template to sanity-check your local GPU setup for PyTorch. Use it at the start of any project to verify the right PyTorch build is installed and that CUDA-backed tensors work on your machine.

Why this exists
- Avoid wasted time later: quickly validate that your GPU, drivers, and PyTorch build are compatible before wiring up bigger models.
- Actionable checks: includes a quick check (`gpu_check.py`) and a verbose probe (`gpu_diag.py`).
- uv-first workflow: fast, reproducible Python installs with lockfile support.

What this template does
- Verifies `torch.cuda.is_available()`.
- Prints the PyTorch CUDA build version and selected GPU name (if present).
- Allocates a small tensor on the GPU to catch runtime issues early.

Prerequisites
- Windows with PowerShell (these commands are Windows-friendly).
- Python 3.13 installed and discoverable on PATH.
- Recent NVIDIA GPU drivers that support your chosen CUDA toolkit version (see notes below).
- uv package manager: https://docs.astral.sh/uv/getting-started/ (install once system-wide).

Install uv (if you don't have it yet)
```powershell
python -m pip install --upgrade pip ; pip install uv
```

Set up the environment with uv
1) Create and activate a virtual environment
```powershell
uv venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies with uv

This repo pins GPU-enabled PyTorch wheels for CUDA 12.6 (torch==2.8.0+cu126, torchvision==0.23.0+cu126) in `requirements.txt`. Make sure your NVIDIA driver supports CUDA 12.6. If not, adjust versions accordingly (see Troubleshooting).

Install as pinned:
```powershell
uv pip install -r requirements.txt
```

Alternatively, if you prefer CPU-only for quick validation:
```powershell
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Run the checks
- Quick check (basic availability + tensor allocation):
```powershell
uv run python gpu_check.py
```

- Verbose diagnostics (version, device count, device name):
```powershell
uv run python gpu_diag.py
```

Expected outputs
- If GPU is available, you'll see `GPU is available: True` and a device name (e.g., `NVIDIA GeForce RTX ...`).
- A small tensor allocation on the GPU should succeed.
- The verbose script will show `torch.__version__`, `torch.version.cuda`, and device details.

Project structure
- `gpu_check.py` — small, defensive check that also allocates a GPU tensor
- `gpu_diag.py` — extended diagnostics and environment echo
- `main.py` — placeholder entry point (you can wire it to call the checks)
- `requirements.txt` — pinned dependencies including GPU-enabled PyTorch
- `pyproject.toml` — basic project metadata (optional packaging)

Why uv over pip
- Speed: uv is significantly faster for installs and resolves.
- Reproducibility: integrates with lockfiles (`uv.lock`) and supports deterministic environments.
- Ergonomics: single tool for managing venvs and installs; `uv run` executes inside the environment.

Troubleshooting
- torch.cuda.is_available() is False
	- Ensure you installed a GPU-enabled torch build that matches your driver’s supported CUDA version. The pinned `+cu126` wheels require CUDA 12.6-capable drivers.
	- Verify that only one CUDA runtime is effectively used; mismatches between driver and wheel can cause failures.
	- Try the verbose script: `uv run python gpu_diag.py` for details.

- ImportError or missing wheel for your Python version
	- Confirm your Python version is supported by the pinned torch/torchvision versions. If not, pick compatible versions from https://pytorch.org/get-started/locally/.

- Need a different CUDA version
	- Generate the exact install command using the PyTorch selector, then update `requirements.txt` accordingly (e.g., `+cu124` or ROCm, or CPU-only).

Optional next steps
- Wire a console script (e.g., `pytorch-gpu-bootstrap`) in `pyproject.toml` that runs the quick check, and have CI fail fast if the check fails.
- Mirror runtime deps from `requirements.txt` into `pyproject.toml` for a single source of truth.

License
This template contains minimal diagnostic code you can copy into any project. Use freely.

