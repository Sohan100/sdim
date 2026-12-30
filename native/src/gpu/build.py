"""
Makes the PTX files in sdim/_gpu_ptx from the kernels in this directory, with clang.

    python native/src/gpu/build.py            writes them
    python native/src/gpu/build.py --check    fails if the sources have changed since they were written

The PTX is in the repository, so a build of sdim needs neither clang nor CUDA. PTX 7.0 for sm_75 runs with every driver from
r445 on and every GPU from Turing on. The first line of a file has the hash of the sources it was made from.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "sdim" / "_gpu_ptx"
MODULES = ("events", "frames", "records", "results", "decode")
FLAGS = ("-std=c++20", "-O3", "--target=nvptx64-nvidia-cuda", "-march=sm_75", "-Xclang", "-target-feature", "-Xclang", "+ptx70",
         "-ffreestanding", "-nostdlib", "-Wall", "-Wextra", "-Werror", "-S", "-o", "-")


def source_hash(module: str) -> str:
    """The hash of a module and all headers, with the line ends of any checkout."""
    texts = [(HERE / name).read_bytes().replace(b"\r\n", b"\n") for name in (*sorted(p.name for p in HERE.glob("*.hpp")), f"{module}.cpp")]
    return hashlib.sha256(b"\0".join(texts) + b"\0" + " ".join(FLAGS).encode()).hexdigest()


def head(module: str) -> str:
    return f"// native/src/gpu/{module}.cpp, made by native/src/gpu/build.py from sources with the hash {source_hash(module)}\n"


def make(module: str, compiler: str = "clang++") -> str:
    made = subprocess.run([compiler, *FLAGS, str(HERE / f"{module}.cpp")], check=True, capture_output=True, text=True).stdout
    return head(module) + "\n".join(line.rstrip() for line in made.splitlines()) + "\n"


def main() -> int:
    old = [m for m in MODULES if not (OUT / f"{m}.ptx").exists()
           or not (OUT / f"{m}.ptx").read_text(encoding="ascii").startswith(head(m))]
    if "--check" in sys.argv:
        print("\n".join(f"{m}.ptx is older than its sources" for m in old) or "the PTX files are up to date")
        return bool(old)
    OUT.mkdir(exist_ok=True)
    for module in MODULES:
        (OUT / f"{module}.ptx").write_text(make(module), encoding="ascii", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
