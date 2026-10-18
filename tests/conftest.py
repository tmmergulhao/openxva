"""Shared pytest configuration for OpenXVA."""

from jax import config

# Enable float64 for numerical validation tests.
config.update("jax_enable_x64", True)
