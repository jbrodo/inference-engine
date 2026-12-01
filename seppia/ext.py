"""Compilazione JIT delle estensioni native (C++/OpenMP e CUDA sm_86) con torch.utils.cpp_extension."""

from __future__ import annotations

import os
import sys
import warnings

import torch

_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "csrc")
_cache: dict[str, object] = {}


def _cpu_flags():
    if sys.platform == "win32":
        return ["/O2", "/openmp", "/arch:AVX2"], []
    native = os.environ.get("SEPPIA_MARCH", "native")
    return ["-O3", f"-march={native}", "-fopenmp", "-ffast-math", "-fno-finite-math-only"], ["-fopenmp"]


def cpu_ext(verbose=False):
    if "cpu" not in _cache:
        from torch.utils.cpp_extension import load

        cflags, ldflags = _cpu_flags()
        _cache["cpu"] = load(
            name="seppia_cpu",
            sources=[os.path.join(_ROOT, "cpu", "moe_cpu.cpp")],
            extra_cflags=cflags,
            extra_ldflags=ldflags,
            verbose=verbose,
        )
    return _cache["cpu"]


def cuda_ext(verbose=False):
    if "cuda" not in _cache:
        from torch.utils.cpp_extension import load

        arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        if not arch and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"  # 8.6 per la RTX 3080 Ti
        _cache["cuda"] = load(
            name="seppia_cuda",
            sources=[os.path.join(_ROOT, "cuda", f) for f in ("bindings.cpp", "moe_kernels.cu", "attention.cu", "w8.cu")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
            verbose=verbose,
        )
    return _cache["cuda"]


def try_cpu_ext():
    try:
        return cpu_ext()
    except Exception as e:  # pragma: no cover
        warnings.warn(f"estensione CPU non compilata ({e}); uso il fallback torch (molto più lento)")
        return None


def require_cuda_ext():
    """Su GPU i kernel sono obbligatori: il percorso torch decomprime gli esperti in VRAM ed esaurisce la memoria."""
    try:
        return cuda_ext()
    except Exception as e:  # pragma: no cover - dipende dalla toolchain
        raise RuntimeError(
            "compilazione dei kernel CUDA fallita. Controlla che nvcc abbia la stessa versione major di CUDA del "
            "tuo PyTorch e supporti il compilatore C++ in uso (si sceglie con le variabili CC e CXX). "
            f"Errore originale: {e}"
        ) from e
