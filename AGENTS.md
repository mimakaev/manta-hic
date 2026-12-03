# Guide for AI assistants (and people in a hurry)

manta-hic predicts Hi-C contact maps from DNA sequence. This file is the short, checked version of what you
need to use or change the library; `README.md`, `docs/INFERENCE.md` and `docs/ARCHITECTURE.md` have the rest.

## Using the library

```python
import pysam
from manta_hic import CachedMicrozoiFetcher, MantaInference

fetcher = CachedMicrozoiFetcher("microzoi_cache_hg38_all.h5", fasta_open=pysam.FastaFile("hg38.fa"))
infer = MantaInference("head.pth", fetcher, device="cuda:0")          # everything else comes from the file
pred = infer.predict("chr1", 20_000_256)                               # wild type, [C, 1024, 1024] O/E
maps, names = infer.predict_mutations("chr1", 20_000_256, {"WT": [], "dE": [("inactivate", lo, hi)]})
```

Rules that prevent wrong results:

- **Two models, one cache.** MicroZoi (sequence -> activations at 256 bp) is precomputed into an HDF5 cache; a
  Manta *head* turns cached activations into a map. Do not run MicroZoi yourself for inference.
- **Head and cache must match in genome and fold set** (`all`, `12`, `34`, `56`, `70`). Both files record it and
  a mismatch raises. Do not pass `check_compat=False` to make an error go away.
- **Never hard-code model geometry.** Read `infer.resolution`, `infer.n_bins`, `infer.bins_pad`,
  `infer.channel_names` from the loaded head.
- **`start_bp` is a multiple of 256.** The map covers `[start_bp, start_bp + n_bins * resolution)`.
- **Output is observed-over-expected**, positive, forward-oriented, a torch tensor on the device. Plot `log2`.
- **Edits are length-preserving**: `("inactivate", lo, hi)`, `("replace", pos, seq)`, `("invert", lo, hi)`,
  `("shuffleK", lo, hi)`. There is no insertion or deletion; use `inactivate` for a deletion.
- **Compare a mutant with the wild type of the same call** (`predict_mutations` with a `"WT": []` condition),
  never with a separate `predict`.
- For sweeps use specs: `random_backgrounds(..., mutations_superset=<all edits>)`, `build_specs`, then
  `infer.infer`, `infer.infer_grouped` or `infer_heads`. A spec whose edit no tile covers is an error.
- Use `infer.predict(chrom, start, n_bins=512, shifts=(-64, 0, 64))` to reproduce the paper's averaging.

## Layout

```
manta_hic/nn/inference.py   MantaInference (predict, predict_mutations, infer, infer_grouped), infer_heads
manta_hic/nn/specs.py       Background, Spec, random_backgrounds, build_specs (plain data, no torch)
manta_hic/nn/fetchers.py    CachedMicrozoiFetcher (cache read, recompute around edits)
manta_hic/nn/manta.py       Manta model, presets, save_manta_checkpoint
manta_hic/nn/microzoi.py    Microzoi model, load_microzoi
manta_hic/nn/fill_cache.py  populate_microzoi_cache, subsample_cache
manta_hic/nn/train_manta.py, train_microzoi.py, save_cooler.py
manta_hic/io/banded.py      BandedHicFile (observed Hi-C); banded_write.py coolers_to_banded
manta_hic/ops/              seq_ops (one-hot, edits), hic_ops (losses, expected), kshuffle, tensor_ops
manta_hic/cli.py            manta_hic {infer,io,train} ...
```

## Changing the library

- Tests: `pytest tests/` (CPU only, about a minute). Lint: `ruff check manta_hic tests` and
  `ruff format --check manta_hic tests` (line length 120).
- **The trained weights are fixed.** Do not change layer shapes or parameter names in `Manta` / `Microzoi`;
  released checkpoints must keep loading strictly. `legacy=True` in `Manta` exists only for old checkpoints.
- **No backwards compatibility otherwise.** Target current Python (3.12+) and current libraries; no version
  shims or fallbacks. Change a call signature if it makes the design cleaner, and update the callers and docs.
- Tensor shapes in comments: `B` batch, `C` channels, `N` bins, `H` heads.
- `configs/microzoi_v2.json` is an untrained experimental recipe (`docs/TODO.md`); the defaults build the
  released first-generation MicroZoi.
