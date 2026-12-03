"""
manta-hic: predict Hi-C contact maps from DNA sequence.

    from manta_hic import CachedMicrozoiFetcher, MantaInference

    fetcher = CachedMicrozoiFetcher("microzoi_cache_hg38_all.h5", fasta_open=pysam.FastaFile("hg38.fa"))
    infer = MantaInference("head.pth", fetcher)
    pred = infer.predict("chr1", 20_000_256)

See README.md and docs/INFERENCE.md.
"""

import os

# Blosc (de)compression thread count for the HDF5 Blosc filter used by the banded Hi-C stores and the
# MicroZoi activation caches. The filter reads this env var; blosc's threads run in C, outside the GIL, so
# this does not contend with Python work. Measured on a blosc-zstd+bitshuffle cache (warm): 1 thread
# 960 MB/s, 4 threads 1516 MB/s, 8 threads 1685 MB/s. Going 4->8 is +11% speed for only +8% CPU (~2 cores
# actually engaged, not 8 -- fast CPUs saturate a chunk quickly), so 8 never over-subscribes here and gives
# more headroom on slower CPUs / under load where the extra threads do get used. `setdefault` lets an
# explicit environment override win.
os.environ.setdefault("BLOSC_NTHREADS", "8")

__version__ = "0.1.0"

# The public entry points, importable from the package root. Resolved lazily so that ``import manta_hic`` (and
# the torch-free ``manta_hic.nn.specs``) stays cheap.
_EXPORTS = {
    "MantaInference": "manta_hic.nn.inference",
    "infer_heads": "manta_hic.nn.inference",
    "CachedMicrozoiFetcher": "manta_hic.nn.fetchers",
    "BandedHicFile": "manta_hic.io.banded",
    "Spec": "manta_hic.nn.specs",
    "Background": "manta_hic.nn.specs",
    "random_backgrounds": "manta_hic.nn.specs",
    "build_specs": "manta_hic.nn.specs",
}
__all__ = sorted(_EXPORTS) + ["__version__"]


def __getattr__(name):
    if name in _EXPORTS:
        from importlib import import_module

        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'manta_hic' has no attribute {name!r}")


def __dir__():
    return __all__
