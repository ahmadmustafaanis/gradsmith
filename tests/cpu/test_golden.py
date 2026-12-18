"""Layer 7: the emitted code for a reference model is snapshotted, so any codegen change is reviewed.

Regenerate with:  UPDATE_GOLDEN=1 uv run pytest tests/cpu/test_golden.py
"""

import os
from pathlib import Path

import torch

import gradsmith
from gradsmith.examples.tiny_llama import LlamaConfig, TinyLlama

GOLDEN = Path(__file__).parent / "golden" / "raw_tiny_llama.py"


def test_raw_codegen_snapshot():
    cfg = LlamaConfig(n_layers=1)
    tok = torch.zeros(2, 8, dtype=torch.long)
    src = gradsmith.compile(TinyLlama(cfg), (tok, tok)).source
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(src)
    assert src == GOLDEN.read_text(), "generated code changed; review the diff and rerun with UPDATE_GOLDEN=1"
