"""Optional Linux kernels. Installation never runs a compiler."""

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SOURCES = {"native": "packed_cpu.cpp", "cuda": "packed_cuda.cu"}
FLAGS = {"native": ["-fPIC"], "cuda": ["-Xcompiler=-fPIC", "--prec-div=true", "-arch=sm_80"]}


def destination(mode):
    src = ROOT / SOURCES[mode]
    tag = hashlib.sha256(src.read_bytes() + repr(FLAGS[mode]).encode()).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "perseus" / "extensions" / platform.machine() / tag / ("_" + src.stem + ".so")


def library(mode):
    target = destination(mode)
    if not target.is_file():
        local = ROOT / target.name
        if local.is_file():
            target = local
        else:
            raise RuntimeError(f"Missing {mode} extension. Run perseus build --backend {mode}")
    return load(mode, target)


def load(mode, target):
    try:
        lib = ctypes.CDLL(str(target))
        getattr(lib, "perseus_" + Path(SOURCES[mode]).stem)
        return lib
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            f"Cannot load {target}. Rebuild with perseus build --backend {mode}: {exc}"
        ) from exc


def build(mode):
    tool = os.getenv("NVCC", "nvcc") if mode == "cuda" else os.getenv("CXX", "g++")
    compiler = shutil.which(tool)
    if not compiler:
        raise RuntimeError(f"Compiler {tool} not found on PATH")
    dest = destination(mode)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / dest.name
        subprocess.run(
            [
                compiler,
                "-O3",
                "-std=c++17",
                "-shared",
                *FLAGS[mode],
                str(ROOT / SOURCES[mode]),
                "-o",
                str(out),
            ],
            check=True,
        )
        load(mode, out)
        os.replace(out, dest)
    return dest
