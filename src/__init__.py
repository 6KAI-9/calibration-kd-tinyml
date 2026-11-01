"""Importing this package sets the GPU determinism flags, before TF can read them."""

from src import determinism

determinism.apply()
