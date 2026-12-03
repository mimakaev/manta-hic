# Training a Manta model on your own contact maps

This page takes you from a Hi-C or Micro-C dataset to a trained model and its genome-wide predicted maps.

You train only the **Manta head**, a small network (about 1.8 million parameters) that turns sequence
activations into a contact map. The sequence model underneath, MicroZoi, is fixed and its activations are
already computed for hg38 and mm10, so training never touches DNA sequence. On one consumer GPU a head takes
an hour or two.

| step | command | you get |
|---|---|---|
| 1. bin and balance the data | `cooler` | one `.mcool` per sample |
| 2. convert to training files | `manta_hic io make-banded` | one `.bhic.h5` per resolution |
| 3. get the activation cache | download, or `manta_hic io fill-cache` | `microzoi_cache_<genome>_<folds>.h5` |
| 4. train | `manta_hic train manta` | one `.pth` per resolution |
| 5. check | `MantaInference` | predicted against measured maps |
| 6. predict the genome | `manta_hic infer save-cooler` | one `.mcool` per sample |

Install the library first (`pip install git+https://github.com/mimakaev/manta-hic`, Python 3.12 or newer).

## 1. Bin and balance the data

Manta works on bins of 256 bp times a power of two: 256, 512, 1024, 2048, 4096, 8192 and 16384 bp. Coolers at
1 kb or 5 kb cannot be used; bin the pairs at 256 bp and aggregate from there. Use UCSC chromosome names
(`chr1`, ...), and hg38 or mm10.

```bash
cooler cload pairs -c1 2 -p1 3 -c2 4 -p2 5 hg38.chrom.sizes:256 sample.pairs.gz sample.256.cool
cooler zoomify sample.256.cool -o sample.mcool -r 256,512,1024,2048,4096,8192,16384 \
    --balance --balance-args "--mad-max 5 --min-nnz 30"
```

Each sample (cell type, condition) becomes one output channel of the model. Samples of one dataset are trained
together in one model; the datasets of the paper group the samples of one study or lineage.

How deep the data must be depends on the resolution you want. You do not have to train all seven resolutions:
a shallow dataset can be trained at 2 kb and coarser only. In Nagano et al. (2026), a model trained on 500
million contacts predicted nearly the same fine structure at 1 kb as one trained on 10 billion.

## 2. Convert to training files

A head reads a banded file: the first 1,024 diagonals of every sample at one resolution, with the balancing
weights, the expected and the bad-bin mask. Make one per resolution, naming the channels in the order of the
coolers:

```bash
for res in 1024 2048 4096 8192; do
  manta_hic io make-banded sampleA.mcool::resolutions/$res sampleB.mcool::resolutions/$res \
      -n sampleA -n sampleB -g hg38 -r $res -o mydata_$res.bhic.h5
done
```

`--dry-run` checks the inputs and prints a summary without writing. The files are 0.1 to 8 GB each.
[`HIC_STORAGE.md`](HIC_STORAGE.md) describes the format.

## 3. Get the activation cache

The cache holds the MicroZoi activations of a genome. Choose it by how you want to use the model:

- **`all`**: MicroZoi trained on every chromosome. Use it for the model you will apply, for example to predict
  mutations or to produce genome-wide maps. Nothing is held out, so it cannot be scored on unseen sequence.
- **`70`** (or `12`, `34`, `56`): MicroZoi trained with two of eight genome folds held out. Use it to measure
  how well a model predicts sequence it has not seen. The head must hold out the same two folds.

A sensible plan is to train one resolution on `70` first, look at the validation score, then train everything
on `all`.

Caches are at <https://flemming.mit.edu/manta_files/>, for hg38 and mm10 and every fold set:

| folder | runs stored | size each |
|---|---|---|
| `caches_1run/` | 1 | ~20 GB |
| `caches_4run/` | 4 | ~85 GB |

```bash
wget https://flemming.mit.edu/manta_files/caches_4run/microzoi_cache_hg38_all.h5
```

Each run is a different random shift and crop of the sequence, and training draws runs at random as
augmentation. The models of the paper were trained on 16-run caches (~360 GB), which are not hosted. Training
runs on the smaller caches too; we have not compared the resulting models. To build a 16-run cache yourself:

```bash
wget https://flemming.mit.edu/manta_files/paper/models/microzoi/microzoi_all.pth
manta_hic io fill-cache -m microzoi_all.pth -f hg38.fa -g hg38 --heldout-folds none \
    -c microzoi_cache_hg38_all.h5 --n-runs 16
```

That takes about 7 hours on an RTX 4090 for hg38 (20 minutes per run) and about 14 GB of GPU memory at the
default batch size (3.5 GB per unit of `--batch-size`). For a held-out cache use `microzoi_70.pth` and `--heldout-folds 7,0`.

Keep the cache on a local SSD. Training reads a random window of it at every step, and a network or spinning
disk will set the speed.

## 4. Train

One command trains one resolution; the resolution is read from the banded file.

```bash
# to apply: every chromosome, no validation. The paper doubles the epochs here.
manta_hic train manta -i mydata_2048.bhic.h5 -c microzoi_cache_hg38_all.h5 -g hg38 \
    -o models/2048 --val-fold -1 --epoch-multiplier 2 --batch-size 4

# to evaluate: folds 7 and 0 held out, fold 7 scored after every epoch
manta_hic train manta -i mydata_2048.bhic.h5 -c microzoi_cache_hg38_70.h5 -g hg38 \
    -o models_heldout/2048 --val-fold 7 --test-fold 0 --batch-size 4
```

The output is `models/2048/mydata_2048.bhic.pth`. With `-m name=path` instead of `-i` you choose the name, and
repeating `-m` trains several datasets at once on one read of the cache, at almost no extra cost in time.

The defaults are the settings of the paper: the small architecture (`--preset opt1M`), learning rate 2e-4,
windows of 512 to 1,024 bins, and a number of epochs set by the resolution:

| resolution, bp | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| epochs | 10 | 20 | 30 | 50 | 80 | 120 | 160 |

An epoch is one pass over the genome in both orientations, so it has half as many windows each time the bin
size doubles. Validation scores rise and then flatten; they do not fall with more training, so there is no
need to stop early. `-e` sets the epochs directly.

After each epoch the trainer prints the validation loss and correlation of every dataset:

```
[train] ep1/50 t_train=95s t_val=12s  mydata:vl=10.678/vsp=0.640
```

`vsp` is the Spearman correlation of predicted and measured observed-over-expected on the validation fold.
For the Micro-C of the paper at 2 kb it is about 0.64 after one epoch and 0.72 after fifty. Shallower data scores
lower because the measured map is noisier, not necessarily because the model is worse.

The checkpoint is saved every five epochs and at the end. It is self-describing: it records the resolution,
the genome, the channel names, the held-out folds, the training settings and the history of every epoch.

```python
import torch
cfg = torch.load("models_heldout/2048/mydata_2048.bhic.pth", weights_only=False)["config"]
print(cfg["channel_names"], [round(h["val"]["spearman"], 3) for h in cfg["history"]])
```

## 5. Check the model

Predict a window and look at it beside the data. With a held-out model, choose a window in the held-out folds.

```python
import pysam
from manta_hic import CachedMicrozoiFetcher, MantaInference

fetcher = CachedMicrozoiFetcher("microzoi_cache_hg38_70.h5", fasta_open=pysam.FastaFile("hg38.fa"))
infer = MantaInference("models_heldout/2048/mydata_2048.bhic.pth", fetcher, device="cuda:0",
                       target="mydata_2048.bhic.h5")
start = 20_000_256
pred = infer.predict("chr1", start)                             # [channels, 1024, 1024], observed/expected
obs = infer.target("chr1", start, adaptive_coarsegrain=True)    # the measured map of the same window
```

The first example notebook plots the two together, and [`INFERENCE.md`](INFERENCE.md) covers sequence edits.

## 6. Predict the whole genome

Run the head of each resolution into the same folder, then add the coarse zoom levels. The result is one
`.mcool` per sample that opens in HiGlass or any cooler tool.

```bash
for res in 1024 2048 4096 8192; do
  manta_hic infer save-cooler -m models/$res/mydata_$res.bhic.pth -c microzoi_cache_hg38_all.h5 \
      -t mydata_$res.bhic.h5 -o predicted/
done
manta_hic infer zoomify-mcool predicted/*.mcool
```

The stored values are the predicted observed-over-expected multiplied by the expected of the measured map on
each chromosome arm, so the files read like balanced contact maps. They carry no balancing weights.

## Hardware

Measured on the Micro-C of the paper (two samples) at 2 kb, 50 epochs, one RTX 4090 or 16 threads of an Intel
i9-14900KF, cache on a local SSD:

| device | batch size | one epoch | whole run | memory |
|---|---|---|---|---|
| RTX 4090 | 4 | 1.8 min | 1.5 h | 7.5 GB on the GPU |
| RTX 4090 | 1 | 2.2 min | 1.8 h | 2.3 GB on the GPU |
| CPU, 16 threads | 1 | about 55 min | about 2 days | 4 GB |

- **Any GPU works.** At `--batch-size 1` training needs about 2.5 GB of GPU memory and is only a fifth slower
  than at batch size 4, so a laptop GPU is enough. The default batch size of 8 does not fit in 24 GB at coarse
  resolutions; use 4 or less.
- **Apple Silicon.** Pass `-d mps`. Inference on an M4 Pro takes about 4 seconds a map and under 1 GB.
  Training at batch size 1 fits in unified memory by the numbers above, but we have not timed it. If the
  default `bfloat16` arithmetic is not available in your PyTorch build, add `--compute-dtype float32`.
- **CPU.** It works and is about 25 times slower than the GPU: two days for one resolution at 2 kb instead of
  two hours. Pass `-d cpu --compute-dtype float32`, and set `OMP_NUM_THREADS` to your core count. It is
  reasonable for one or two resolutions and not for a full set.
- **Other resolutions.** We timed 2 kb only. The other resolutions should take a similar one to two and a
  half hours each on the GPU, because finer resolutions have more windows per epoch and fewer epochs.
- **Host memory and disk.** The trainer uses about 4 GB of RAM. Disk is the cache (20 to 360 GB) plus the
  banded files.

Building a cache is the one step that needs a GPU with more memory; downloading a cache avoids it.

## Limits

- **Genomes.** hg38 and mm10. The fold assignment, the chromosome arms and the hosted caches exist for these
  two only.
- **The trunk is fixed.** `manta_hic train microzoi` trains MicroZoi itself, on the Borzoi training data. It is
  a far larger job and you do not need it to train on new contact maps.
- **A head and its cache go together.** A head works only with a cache of the same genome and fold set. Both
  files record this and the library refuses a mismatch.
