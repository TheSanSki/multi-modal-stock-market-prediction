"""Vercel serverless entrypoint: exposes the FastAPI app."""

import os
import sys

# Vercel runs this file from api/, so make the repo root importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.main import app  # noqa: E402,F401
