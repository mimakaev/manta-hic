# manta-hic

**Predict Hi-C contact maps from DNA sequence** — a neural network that turns a stretch of genome (with any
edits you like) into a predicted Hi-C map, so you can ask *in silico* how sequence changes reshape 3D genome
organization.

```python
pred = infer.predict("chr1", 20_000_256)                                        # a predicted Hi-C map
maps, names = infer.predict_mutations("chr1", 20_000_256, {"WT": [], "dE": [enhancer]})
effect = (maps["dE"] / maps["WT"]).log2()   # the enhancer's predicted effect on the contact map
```

## What it is

Two models trained separately and joined by a **cache of activations**:

1. **MicroZoi** — a Borzoi-like sequence model (single 256 bp resolution, transformer with rotary
   embeddings). Sequence → per-bin activations. Its receptive field is ~786 kb.
2. **Manta** — takes MicroZoi activations over a wide window → a 2D Hi-C map
   `[channels, n_bins, n_bins]` (1024×1024 bins) at the resolution the model was trained for
   (1024 / 2048 / 4096 / … bp).

MicroZoi is expensive, so its activations are **precomputed once per genome into large HDF5 caches**, and
Manta predicts by slicing those caches. For a mutation, only the handful of cache tiles the edit touches are
recomputed on the fly — so a wild-type-vs-mutant comparison is cheap and exact. Trained Manta checkpoints are
**self-describing**: resolution, channels, channel names, genome and held-out folds all travel inside the file.

## Install

Requires **Python ≥ 3.12** and PyTorch ≥ 2.6.

```bash
pip install git+https://github.com/mimakaev/manta-hic
# or, from a clone:
pip install -e .
```

Everything is plain `pip`-installable (no build hacks). See `requirements.txt` for the dependency floors.

**Device.** A CUDA GPU is fastest, but not required: the model also runs on **Apple Silicon (Metal / `mps`)**
and on CPU. Pass the device to `MantaInference(..., device=...)` (and `--device` to the CLI). On a MacBook
(M4 Pro) a single 1024×1024 map at 2048 bp predicts in ~4 s and uses well under 1 GB — inference and
batch-size-1 training both fit comfortably in unified memory. A portable device pick:

```python
import torch
device = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
```

## Data

Inference needs two files plus a genome:

| file | what | needed for |
|---|---|---|
| a **Manta head** (`*.pth`) | a trained model for one Hi-C dataset at one resolution (self-describing) | always |
| a **MicroZoi cache** (`microzoi_cache_<genome>_<folds>.h5`) | precomputed activations for a genome (MicroZoi weights embedded) | always |
| the **reference FASTA** (`hg38.fa` / `mm10.fa`, UCSC names) | genome sequence | only for **sequence edits** |
| a **banded Hi-C file** (`*.bhic.h5`) | the observed data a head was trained on | plotting against data, training |

**Which cache goes with which head.** MicroZoi was trained five times: on the whole genome (`all`) and with two
of the eight Borzoi folds held out (`12`, `34`, `56`, `70`). Each has its own cache per genome, and every head
was trained on one of them. A head works only with the cache of its own genome and fold set; both files record
these, and loading a mismatched pair raises. Use an `all` head and cache for the best prediction of any locus,
and a held-out pair to predict loci the model has not seen in training.

**Cache sizes.** A cache stores several stochastic MicroZoi runs: 16 runs is ~360 GB per genome, 4 runs ~85 GB,
1 run ~20 GB. Four runs are what the paper's predictions use. Caches can be downloaded or rebuilt from the
MicroZoi checkpoints (`manta_hic io fill-cache`, about 20 min per run for hg38 on one RTX 4090; see
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

**Downloads.** Everything is at <https://flemming.mit.edu/manta_files/> (its README describes the folders; take
the folder you need rather than mirroring it, the whole is several terabytes):

| what | where | size |
|---|---|---|
| trained heads: `manta_heads/<genome>/folds_<set>/<resolution>/<dataset>.pth` | [`paper/models/`](https://flemming.mit.edu/manta_files/paper/models/) | 10 GB in all, ~10 MB a head |
| MicroZoi checkpoints | [`paper/models/microzoi/`](https://flemming.mit.edu/manta_files/paper/models/microzoi/) | 0.7 GB each |
| caches, 1 run | [`caches_1run/`](https://flemming.mit.edu/manta_files/caches_1run/) | ~20 GB each |
| caches, 4 runs | [`caches_4run/`](https://flemming.mit.edu/manta_files/caches_4run/) | ~85 GB each |
| banded Hi-C files | [`paper/hic/banded/`](https://flemming.mit.edu/manta_files/paper/hic/banded/) | 0.1 to 8 GB each |
| genome-wide predicted maps (`.mcool`, from 256 bp) | [`predicted_coolers/`](https://flemming.mit.edu/manta_files/predicted_coolers/) | ~20 GB a track |
| demo set of the notebooks | [`demo/`](https://flemming.mit.edu/manta_files/demo/) | 2.4 GB |

For example, the genome-wide human cache and the Micro-C head at 2048 bp:

```bash
wget https://flemming.mit.edu/manta_files/caches_1run/microzoi_cache_hg38_all.h5
wget https://flemming.mit.edu/manta_files/paper/models/manta_heads/hg38/folds_all/2048/krietenstein.pth
```

The models are also in the Zenodo record of the paper. The example notebooks download the demo set (one head,
chr14 of one cache) on their own.

## Quick start

```python
import pysam
from manta_hic import CachedMicrozoiFetcher, MantaInference

fetcher = CachedMicrozoiFetcher("microzoi_cache_hg38_all.h5", fasta_open=pysam.FastaFile("hg38.fa"))
infer = MantaInference("head.pth", fetcher, device="cuda:0", target="observed.bhic.h5")
print(infer.resolution, infer.channel_names)         # read from the checkpoint

# wild type: one map, [channels, 1024, 1024] observed-over-expected (view as log2); start is a multiple of 256
start = 20_000_256
pred = infer.predict("chr1", start)
obs = infer.target("chr1", start, adaptive_coarsegrain=True)    # the observed map for the same window

# sequence edits: silence an enhancer, compare with the matched wild type
E = ("inactivate", start + 400_000, start + 402_000)
maps, names = infer.predict_mutations("chr1", start, {"WT": [], "dE": [E]})
effect = (maps["dE"] / maps["WT"]).log2()
```

`predict` is deterministic: it averages cached MicroZoi runs and both strands. `predict_mutations` predicts
every condition on the same set of backgrounds, so the conditions differ only by their edits. Edits are
length-preserving: `inactivate`, `replace`, `invert`, `shuffleK`. Sweeps over many elements or several heads
use the spec layer underneath (`build_specs`, `infer_grouped`, `infer_heads`). All of it is in
[`docs/INFERENCE.md`](docs/INFERENCE.md).

## Example notebooks

Runnable, in reading order — see [`example_notebooks/`](example_notebooks/) (each resolves its data from
`example_notebooks/data/`; download instructions are in that folder's README).

| notebook | what it shows |
|---|---|
| [`01_getting_started`](example_notebooks/01_getting_started.ipynb) | load a model + cache, predict a map, plot it against the observed Hi-C |
| [`02_loop_anchor_silencing`](example_notebooks/02_loop_anchor_silencing.ipynb) | does silencing a loop anchor break the loop? a first mutation experiment |
| [`03_spec_sweeps`](example_notebooks/03_spec_sweeps.ipynb) | the same experiment written as a sweep: specs, backgrounds, averaging by tag, several heads on one fetch |
| [`advanced_spec_geometry`](example_notebooks/advanced_spec_geometry.ipynb) | internals: how a mutation becomes the tiles that get recomputed |

## Documentation (deep dives)

Reference material for when you need the details:

- [`docs/INFERENCE.md`](docs/INFERENCE.md) — the inference API, the conventions (coordinates, orientation,
  matched pairs, tiles), sweeps, and genome-wide export to coolers.
- [`docs/TRAINING.md`](docs/TRAINING.md) — training a model on your own contact maps, step by step, and the
  hardware it needs.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — the two-model design, the activation cache, fold sets and
  resolutions.
- [`docs/HIC_STORAGE.md`](docs/HIC_STORAGE.md) — the banded (`.bhic.h5`) Hi-C storage used for targets.

## Command line

`manta_hic --help` lists everything; each command documents its options.

| command | does |
|---|---|
| `manta_hic infer save-cooler` | predict a whole genome into one `.mcool` per channel, as the resolution level of the head |
| `manta_hic infer zoomify-mcool` | add the coarse zoom levels to predicted `.mcool` files, in place |
| `manta_hic io fill-cache` | build a MicroZoi activation cache for a genome |
| `manta_hic io subsample-cache` | copy a cache keeping fewer runs and/or chromosomes |
| `manta_hic io make-banded` | convert balanced coolers into a banded training file |
| `manta_hic train manta` | train one or several Manta heads on a cache |
| `manta_hic train microzoi` | train the MicroZoi trunk |

## Attribution & license

Apache-2.0 (`LICENSE`). The transformer block is adapted from Meta's Llama 2 code, which carries its own license
(`manta_hic/LLAMA_2_LICENSE.txt`, see `NOTICE`). Tensor-shape convention used throughout:
`B` batch, `C` channels, `N` bins, `H` heads.
