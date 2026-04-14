"""NeuroLens backend entry point.

Usage:
    cd d:\\ni-project\\neurolens
    python run.py
"""

import os
import uvicorn

if __name__ == "__main__":
    # Ensure cwd is the neurolens project root so reload_dirs works
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    uvicorn.run(
        "backend.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=["backend"],
    )
