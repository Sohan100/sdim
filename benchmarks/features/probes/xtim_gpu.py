"""`xtim.gpu`: GPU sampling and scoring of xdem models. sdim has no GPU backend."""

import json
from pathlib import Path

from . import MISSING, UNWANTED, entry
from .xtim_common import SD, XT

PROBES = []

# What a user calls: whether a GPU can be used, and whether it can serve a model.
USER = {
    "xtim.gpu.available": ("out = gpu.available()\n",
                           "sdim has no GPU sampling, so nothing says whether a GPU is usable."),
    "xtim.gpu.supports": ("out = list(gpu.supports('error(0.25) D0\\n'))\n",
                          "sdim has no GPU sampling, so nothing says whether a GPU can serve a model."),
}
for ident, (ref, note) in USER.items():
    PROBES.append(entry(ident, MISSING, ref=XT + "from xtim import gpu\n" + ref,
                        code=SD + "import sdim.gpu\n", use=2, work="L", note=note, grid="none",
                        q="xtim's GPU path serves qubit xdem files"))

# The rest is the machinery behind XdemSampler(device=...), which is what a user calls (see
# xtim.XdemSampler.device).
REASONS = {
    "backend": "The GPU backend object that XdemSampler(device=) creates and drives; a user calls XdemSampler.",
    "cuda": "The CUDA kernel launcher and program source behind XdemSampler(device='cuda'); not called by a user.",
    "launch": "The abstract launcher interface behind the CUDA and Metal launchers; not called by a user.",
    "metal": "The Metal kernel launcher behind XdemSampler(device='metal'); not called by a user.",
    "structure": "Internal planning of the GPU kernels (axis order, packing tables); not called by a user.",
    "tables": "Internal tables, hashes and work plans of the GPU kernels; not called by a user.",
}
_ITEMS = json.loads((Path(__file__).resolve().parents[1] / "inventory" / "xtim.json").read_text())["items"]
for _item in _ITEMS:
    _ident = _item["id"]
    if _ident.startswith("xtim.gpu.") and _ident not in USER:
        PROBES.append(entry(_ident, UNWANTED, note=REASONS[_ident.split(".")[2]], grid="none"))
