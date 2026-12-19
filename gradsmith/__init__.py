"""gradsmith: raw, proof-backed backprop generated from PyTorch architectures."""

from .api import CompiledModel, compile, generate
from .check import CheckReport, check  # noqa: A004

__all__ = ["CheckReport", "CompiledModel", "check", "compile", "generate"]
