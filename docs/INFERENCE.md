# Inference

How to predict Hi-C maps, and the effect of sequence edits, with a trained Manta model. Start with the
`example_notebooks/` for a guided tour; this is the reference.

## What you need

| object | what it is |
|---|---|
| a **head** (`*.pth`) | a trained Manta model for one dataset at one resolution. Self-describing: resolution, window size, channel names, genome and fold set are stored in the file. |
| an **activation cache** (`microzoi_cache_<genome>_<folds>.h5`) | the MicroZoi output for a genome, precomputed. Stores several stochastic *runs*, both strands, and the MicroZoi weights. |
| the **reference FASTA** | only for sequence edits (MicroZoi is rerun around each edit). |
| a **banded Hi-C file** (`*.bhic.h5`), optional | the observed data the head was trained on, to plot against a prediction. |

```python
import pysam
from manta_hic import CachedMicrozoiFetcher, MantaInference

fetcher = CachedMicrozoiFetcher("microzoi_cache_hg38_all.h5", fasta_open=pysam.FastaFile("hg38.fa"))
infer = MantaInference("head.pth", fetcher, device="cuda:0", target="observed.bhic.h5")
infer.resolution, infer.n_bins, infer.channel_names, infer.genome, infer.heldout_folds
```

**A head works only with the cache of its own genome and fold set.** MicroZoi was trained five times: on
every fold (`_all`) and with a pair of folds held out (`_12`, `_34`, `_56`, `_70`). A head trained on the
`_70` cache needs the `_70` cache; to predict a locus the model has not seen, use the head and cache whose
held-out folds contain it. Caches and heads both record genome and held-out folds, and `MantaInference`
raises on a mismatch (`check_compat=False` overrides; a file that records nothing is not checked).

## Wild type: `predict`

```python
pred = infer.predict("chr1", 20_000_256)        # [channels, 1024, 1024] observed-over-expected, on device
obs = infer.target("chr1", 20_000_256, adaptive_coarsegrain=True)   # the observed counterpart
```

The window is `[start_bp, start_bp + n_bins * resolution)`. `start_bp` must be a multiple of 256 bp (the
MicroZoi bin); the map's bin grid starts there. The model outputs **observed over expected** (O/E), a
positive ratio; view it as `log2`.

`predict` is deterministic and averages at three levels, all in linear O/E:

| level | argument | what is averaged |
|---|---|---|
| runs | `runs=None` (runs 0-3, or all in a smaller cache), an int `k` (runs `0..k-1`) or a list | the **activations** of the cached MicroZoi runs; the head runs once on their mean |
| strands | `rc="average"` (default), `False` (forward only), `True` (reverse only) | the map from the reverse-complement activations, flipped back, with the forward map |
| placements | `n_bins=`, `shifts=(0,)` | a region smaller than the model window is centred in it and the window is slid by each shift (in Hi-C bins) |

```python
# the recipe used for the maps in the paper: 4 runs, both strands, 3 placements of a 512-bin region
pred = infer.predict(chrom, start_bp, n_bins=512, shifts=(-64, 0, 64))
obs = infer.target(chrom, start_bp, n_bins=512)
```

Every placement must contain the region (`n_bins + 2 * max|shift| <= infer.n_bins`), so the full window
admits only `shifts=(0,)`.

## Sequence edits: `predict_mutations`

```python
E = ("inactivate", 20_400_000, 20_402_000)
P = ("inactivate", 20_900_000, 20_901_500)
maps, names = infer.predict_mutations(
    "chr1", 20_000_256, {"WT": [], "dE": [E], "dP": [P], "dEP": [E, P]}, rng_seed=0
)
effect = (maps["dE"] / maps["WT"]).log2()        # [channels, 1024, 1024]
```

An edit is a tuple in genomic coordinates:

| edit | meaning |
|---|---|
| `("inactivate", lo, hi)` | replace `[lo, hi)` with inert sequence (a quiescent region, 4-nt shuffled). The length-preserving stand-in for a deletion. Random. |
| `("replace", pos, seq)` | write `seq` at `pos` |
| `("invert", lo, hi)` | reverse-complement in place |
| `("shuffleK", lo, hi)` | shuffle preserving K-nucleotide content (`"shuffle"` = `"shuffle2"`). Random. |

**Only length-preserving edits are supported.** The cache is a fixed genomic bin grid; an insertion or a
deletion would shift everything downstream, and wild type and mutant would no longer be comparable bin by
bin. Use `inactivate` for a deletion and `replace` to write a sequence over an equally long stretch.

Each condition is predicted on a set of **backgrounds** and the maps are averaged. A background is one
cached run and strand (`runs`, `rc` as in `predict`), a random shift of the recomputed tiles
(`max_shift_bins`), and its own realization of the random edits. With `backgrounds="matched"` (default)
all conditions share every background, so within a background two conditions differ only where their
edits differ, and the averaged maps can be compared directly. `backgrounds="random"` gives each condition
its own backgrounds: the spread then shows run-to-run variability, not an effect.

`predict_mutations` calls the head once per background and averages maps, while `predict` averages
activations and calls the head once. The two wild types differ by far less than two single runs do
(median 0.005 vs 0.02 in log2 on a 2 kb model); compare a mutant with the `"WT"` of the same call, not
with `predict`.

Edits must be far enough from the edges for their tiles to fit inside the activations the model reads
(`infer.fetch_span(start_bp)`: the window plus `bins_pad` bins on each side). With the defaults that is
about 120 kb of room below an edit and 330 kb above it, so at 512 bp resolution (a 524 kb window) only
edits near the middle fit. An edit too close to an edge raises.

## Sweeps: the spec layer

`predict_mutations` is a wrapper. A sweep over many elements, or over several heads, is written with
specs directly (notebook `03_spec_sweeps`).

```python
import numpy as np
from manta_hic import build_specs, infer_heads, random_backgrounds

rng = np.random.default_rng(0)
bgs = random_backgrounds("chr1", 20_000_256, runs=4, reverse="both", mutations_superset={E, P}, rng=rng)
specs = build_specs(bgs, {"WT": [], "dE": [E], "dEP": [E, P]}, rng=rng, fasta=fetcher.fasta_open)

maps, names = infer.infer(specs)                              # every map, one per spec
groups = infer.infer_grouped(specs, ["mutation_set"])         # [(tags, mean map, names)], streaming
for head, head_maps in zip(heads, infer_heads(heads, specs)): # several heads, one activation fetch
    ...                                                       # reduce head_maps before the next head runs
```

| layer | function | does |
|---|---|---|
| specs | `manta_hic.nn.specs`: `random_backgrounds`, `build_specs` (also `background_for`, `variant_specs`) | plain data, no torch: lay out the tiles, draw shifts, freeze random edits |
| activations | `CachedMicrozoiFetcher.fetch_activations_batch` / `MantaInference.fetch_activations` | cache read + MicroZoi recompute of the tiles + splice; identical reads and recomputes are done once |
| maps | `MantaInference.infer`, `infer_grouped`, `maps_from_activations`; `infer_heads` | head forward, reverse maps flipped to forward, channel selection, averaging by tag |
| one call | `MantaInference.predict_mutations` | all of the above for one window |

- A **`Background`** fixes the cache read and the recompute geometry: `chrom`, `map_start_bp`, `run_idx`,
  `reverse`, `tile_offset_bins` and the `tiles` to recompute. Build backgrounds from the **superset** of
  every edit any of their specs will carry, so that all conditions recompute the same tiles.
- A **`Spec`** is a background plus `mutations` (frozen: no `inactivate`/`shuffle` left), an optional
  `channels` subset (indices or names) and free-form `tags`.
- `build_specs(backgrounds, {name: edits})` crosses the two and freezes the random edits once per
  (background, condition), so averaging over backgrounds also averages over realizations. Tags carry
  `background` (index) and `mutation_set` (name), plus `background_meta` / `set_meta` if given.
- `infer_grouped(specs, group_by)` averages the maps that share the `group_by` tags; everything else is
  averaged over. Memory is one map per group.
- `infer_heads(heads, specs)` is for many heads on the same loci: the heads must share the fetcher,
  resolution and window geometry. It is a generator, so only one head's maps are held at a time.
- **`window_bins`** (in `infer`, `infer_grouped`, `infer_heads`, `predict_mutations`) runs the model on a
  window smaller than `n_bins`. Heads are trained on windows of several sizes (512 to 1024 bins), so this
  is a valid input; maps are then `[C, window_bins, window_bins]`. A sweep centred on small elements gains
  speed and loses little: the cCRE sweep of the paper uses 768 bins. `fetch_activations` + `maps_from_activations` are the two halves if you
  need to interleave your own code.

## Conventions

**Coordinates.** Everything is genomic bp on the forward strand: window starts, edit positions, tiles.
Activations are on a 256 bp grid, so `start_bp % 256 == 0`; a Hi-C bin is `resolution` bp.

**Orientation.** A reverse background reads reverse-complement activations and the head produces a
reverse-oriented map; it is flipped back (`flip` of both axes) before it is returned. Every map you
receive is forward-oriented, whatever `rc` was.

**Matched pairs need no pairing logic.** All randomness is resolved when specs are built. Two specs on
the same background read the same cache window and recompute the same tiles, so they differ only where
their edits differ.

**Tiles.** Around each edit MicroZoi is rerun on whole tiles (1,536 bins = 393 kb of output each, from a
786 kb input) and the result is spliced into the cached activations, also for the wild type of a matched
pair. A tile covers each edit with a margin of `soft_causality + max_shift` on both sides (defaults
256 + 256 bins of 256 bp in `random_backgrounds`; `predict_mutations` uses a 100-bin shift). The
per-background `tile_offset_bins` then slides the whole pattern by up to `max_shift`, which leaves at
least `soft_causality` between an edit and the seam with the cache. Nearby edits share a run of tiles.
The margins are conservative choices, not measured limits. Tiles start at the lower edge of the covered
interval rather than being centred on it, so at zero shift an edit sits closer to the start of its tile
than to its end; both margins are still respected.

**Errors instead of silent wild type.** A spec whose edit lies outside its background's tiles, or whose
background has no tiles, is rejected, as is an unfrozen random edit. Before version 0.1 such specs
returned the wild type.

**Runs.** A cache run is one MicroZoi pass over the genome with its own sub-bin shift, tile crop and tile
phase. Run 0 is the same data in the 16-run, 4-run and 1-run caches. Asking for a run the cache does not
hold raises.

## Genome-wide export to coolers

```bash
manta_hic infer save-cooler -m head_2048.pth -c microzoi_cache_hg38_all.h5 -t observed_2048.bhic.h5 -o out/
manta_hic infer save-cooler -m head_4096.pth -c microzoi_cache_hg38_all.h5 -t observed_4096.bhic.h5 -o out/
manta_hic infer zoomify-mcool out/*.mcool
```

`save-cooler` writes one `.mcool` per output channel (`out/<channel>.mcool`) and puts the prediction in it as
the level of the head's resolution (`out/<channel>.mcool::resolutions/2048`). Run it with the heads of
several resolutions into the same directory and each file collects one predicted level per head, with no
intermediate files; a level that is already there raises unless `--overwrite`.

- Every chromosome arm is swept with overlapping windows (`--steps` per window length, default 8) and the
  overlaps are averaged. Windows never cross a centromere.
- Each window uses the mean activation of cache runs `0..n-1` (`--n-runs`) and both strands
  (`--no-reverse` to skip), the same recipe as `predict`.
- Pixel values are `prediction * expected`, with the per-arm expected of the banded `-t` file, so the
  cooler reads like balanced Hi-C; bins carry `weight = 1`.
- Output is streamed: memory stays bounded and no temporary files are written.
- Values are float32 rounded to `--mantissa-bits` (default 7: relative error at most 0.4%, a quarter of the
  size), gzip-compressed.

`zoomify-mcool` adds, in place, the coarse levels above the coarsest prediction (doubling until the genome
is a few hundred bins), which is what a browser needs to zoom out. Whole hg38 on one RTX 4090 takes about 70 min at 256 bp, 20 min at
1024 bp and 10 min at 16384 bp, and a track with all seven resolutions is about 20 GB.
