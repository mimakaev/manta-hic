# Architecture

How the pieces fit together. For the inference API see [`INFERENCE.md`](INFERENCE.md); for the target storage
see [`HIC_STORAGE.md`](HIC_STORAGE.md).

## Two models, one cache

Predicting Hi-C from sequence is split into two models trained separately:

- **MicroZoi** (`manta_hic/nn/microzoi.py`, class `Microzoi`) — a Borzoi-like sequence model at a single 256 bp
  resolution: convolutions → a rotary-embedding transformer tower. Sequence → per-256bp-bin activations. The
  cached output is the transformer trunk ("mha", 1024 channels); it is **genome-agnostic** in that the trunk is
  shared, though of course the activations depend on the input sequence. Receptive field = 2^19 + 2^18 =
  786,432 bp.
- **Manta** (`manta_hic/nn/manta.py`, class `Manta`) — a 1D→2D convolutional model. It consumes MicroZoi
  activations (1024 trunk channels + 8 positional-encoding channels = 1032) over a wide window and produces a
  2D Hi-C map `[channels, n_bins, n_bins]`. The released models use `n_bins = 1024` with `bins_pad = 64`
  bins of context on each side (both are stored in the checkpoint). `channels` is the number of Hi-C tracks the model was trained on.

Because MicroZoi is expensive, its activations are **precomputed once per genome into a large HDF5 cache**, and
Manta trains and infers by slicing that cache. Running Manta itself is cheap.

## The activation cache

A cache (`microzoi_cache_<genome>_<fold>.h5`, built by `manta_hic io fill-cache`) stores, for one genome:

- root attributes: `genome`, `heldout_folds` (the Borzoi folds the MicroZoi model held out of training; empty
  for a model trained on every fold), `microzoi_version`, `N_runs`, `BIN_BP` (256), `CACHE_OVERHANG_BP`, and the
  build parameters;
- `model_blob`: the exact MicroZoi trunk weights the cache was built with, so a fetcher rebuilds the right model
  to recompute activations around a sequence edit;
- `N_runs` **stochastic runs** as groups `run0`…`run{N-1}`. Each run is one pass over the genome with its own
  sub-bin shift, tile phase and crop, and holds the **forward** and **reverse-complement** activations of every
  chromosome (`runN/chr1_forward`, `runN/chr1_reverse`), float16, `[1032, n_bins]`.

**A cache belongs to one MicroZoi model, and a Manta head to one cache.** MicroZoi was trained five times: on
every fold (`all`) and with two folds held out (`12`, `34`, `56`, `70`). A head trained on a cache is valid
only with a cache of the same genome and fold set; training and inference compare `genome` and `heldout_folds`
of the two and refuse a mismatch.

Runs trade size for averaging depth: 16 runs is ~360 GB per genome, 4 runs ~90 GB, 1 run ~22 GB. Four runs
reproduce the paper's predictions (they use runs 0-3). `manta_hic io subsample-cache` copies a cache keeping
only some runs and/or chromosomes.

`CachedMicrozoiFetcher` (`manta_hic/nn/fetchers.py`) reads windows from the cache and, for a **mutation**,
recomputes only the tiles the edit touches (rebuilding MicroZoi from `model_blob`, using the FASTA) and splices
them in — so a wild-type/mutant pair differs only where the mutation acts.

### Building vs. downloading a cache

Building a genome-wide cache is the one GPU-heavy step. On one RTX 4090 an hg38 cache takes about 20 min per run
(7 h for 16 runs) at batch size 4 and ~14 GB of GPU memory; mm10 is ~15% faster.

On an Apple-Silicon laptop (M4 Pro, `mps`) `fill-cache` processes one MicroZoi tile-batch of 4 in ~2.2 s, which
for hg38 works out to about:

| runs | build time (M4 Pro) | size on disk |
|---|---|---|
| 2  | ~6.4 h  | ~41 GB  |
| 4  | ~12.5 h | ~81 GB  |
| 8  | ~24.7 h | ~162 GB |
| 16 | ~49 h   | ~325 GB |

(Higher runs are progressively slower per run: `crop_mha` grows across runs, so later runs lay more overlapping
tiles.) **On a laptop, download a prebuilt cache or build a single chromosome** (`--chrom chr14`); build genome-wide
caches on a CUDA machine. Note MicroZoi batching does
**not** speed up `mps` (per-sample time is flat and memory scales linearly — ~8 GB per batch item), so on a Mac
use `--batch-size 1` or `2`; the CUDA default of 4 reserves ~26 GB and can push a laptop into swap.

## Resolutions

A Manta model works at one resolution, set by its tower height: `resolution = 2 ** (tower_height + 9)` — i.e.
1024, 2048, 4096, 8192, 16384 bp (and 256/512 at the floor). Trained resolutions are a property of the
checkpoint, not something you pass in.

## Self-describing checkpoints

`save_manta_checkpoint` writes `{"state_dict": ..., "config": {...}}`. `config` carries `resolution`, `n_bins`,
`bins_pad`, `tower_height`, `output_channels`, `channel_names`, `genome`, the architecture (`model_params`), the
training settings including the validation and test folds (`train_meta`), and the per-epoch training history. So
loading is `MantaInference("head.pth", fetcher)`: nothing about the model's shape, labels, genome or folds has
to be supplied, and a cache or target file that disagrees is rejected.

MicroZoi checkpoints (`microzoi_<folds>.pth`) are plain state dicts of the first-generation architecture, which
is what `Microzoi()` builds by default.

## Targets

Training targets (observed Hi-C) are stored in the **banded** `.bhic.h5` format (`manta_hic/io/banded.py`),
which is also what `MantaInference(target=…)` reads to plot predictions against truth. See
[`HIC_STORAGE.md`](HIC_STORAGE.md).

## Training

[`TRAINING.md`](TRAINING.md) is the step-by-step guide; in short:

1. **Targets**: `manta_hic io make-banded` turns balanced coolers (one per channel) into a banded file.
2. **Cache**: `manta_hic io fill-cache -m microzoi_70.pth -f hg38.fa -g hg38 --heldout-folds 7,0 -c cache.h5`.
3. **Head**: `manta_hic train manta -i data_2048.bhic.h5 -c cache.h5 -o out/ --val-fold 7 --test-fold 0`
   (`--val-fold -1` on an `all` cache). The validation and test folds must be the folds the cache's MicroZoi
   held out. Several heads can be co-trained on one cache (`-m name=path`, repeatable).

`manta_hic train microzoi -p configs/microzoi_v1.json` trains the trunk itself on the Borzoi targets re-expressed
at 256 bp; that file is the recipe of the released trunks, with the training-data location to fill in.

## Package layout

```
manta_hic/
  nn/     microzoi.py, manta.py, layers.py      the two models
          fetchers.py                           cache read + recompute around edits (CachedMicrozoiFetcher)
          inference.py                          MantaInference, infer_heads
          specs.py                              spec layer for edits and sweeps (plain data, no torch)
          save_cooler.py                        genome-wide prediction to coolers
          fill_cache.py                         cache builder; train_manta.py, train_microzoi.py
          training_meta.py                      Borzoi folds and target tables
  io/     banded.py, banded_write.py            banded Hi-C target storage
          predicted_cooler.py                   streaming cooler writer
  ops/    seq_ops.py, kshuffle.py, hic_ops.py, tensor_ops.py
  data/   Borzoi fold and target tables
```
