# Example notebooks

Runnable examples of using a trained Manta model. Read them in order.

| notebook | what it shows |
|---|---|
| [`01_getting_started`](01_getting_started.ipynb) | Load a model and a cache, predict a map (`predict`), plot it against the observed Hi-C (`target`), and make a first sequence edit (`predict_mutations`). Start here. |
| [`02_loop_anchor_silencing`](02_loop_anchor_silencing.ipynb) | A mutation experiment: silence each anchor of a predicted loop and see whether the loop depends on it. |
| [`03_spec_sweeps`](03_spec_sweeps.ipynb) | The same experiment written the way a large sweep is: specs, backgrounds, averaging by tag, several models on one fetch. |
| [`advanced_spec_geometry`](advanced_spec_geometry.ipynb) | Internals: how an edit becomes the MicroZoi tiles that get recomputed. No model needed. |

## Prerequisites

- `manta-hic` installed (see the top-level [README](../README.md)), plus `matplotlib` and `jupyter`. A CUDA GPU is
  fastest; Apple Silicon (`mps`) and CPU also work, and the notebooks pick the device themselves.
- The demo data in [`data/`](data/): the first cell of each notebook downloads it (~2.5 GB of model, cache
  slice and observed data, plus the hg38 reference). See [`data/README.md`](data/README.md).

The notebooks read `data/` relative to this folder, so start Jupyter here.

## Where to go next

- [`docs/INFERENCE.md`](../docs/INFERENCE.md) — the inference API and its conventions.
- [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) — the two models, the activation cache, training.
