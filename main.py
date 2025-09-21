"""Project entrypoint (overall application)

This module serves as the main entrypoint for the overall project, separate
from the pytorch-gpu-bootstrap template utilities (e.g., gpu_check, gpu_diag).
Keep project-specific orchestration here and invoke the bootstrap checks only
when you want to validate the runtime environment.
"""

def main():
    """Run the main application logic.

    Keep this focused on your application. If needed, import and execute
    environment/bootstrap checks (like GPU diagnostics) before model loading
    or heavy compute to fail fast with actionable messages.
    """
    print("Hello from main project!")


if __name__ == "__main__":
    main()
