"""Shared test fixtures/env vars. pytest loads this before any test module."""
import os

# Force headless-EGL rendering. Must be set before mujoco is imported anywhere.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
