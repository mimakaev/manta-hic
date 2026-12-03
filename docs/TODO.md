# Known limitations and open items

- **Tile placement around an edit is not centred.** The tiles that are recomputed start at the lower edge of
  the interval an edit needs covered (`nn/specs.py`, `tile_pattern`), so at zero shift an edit sits about
  131 kb from the start of its tile and 262 kb from its end with the default margins. The required margin holds
  on both sides. Centring the tile would be tidier, but it changes the recompute geometry, so results would no
  longer be identical to those of the published sweep.

- **`create_expected_matrix` is misnamed** (`ops/hic_ops.py`): it returns the distance expectation multiplied by
  the per-bin balancing weights, i.e. the expected *raw* counts, not the plain distance expectation.

- **Checkpoints trained from sequence** (`train manta --from-sequence`, an ablation) record a `resolution` in
  their config that is not meaningful; take the resolution from the training file.

- **MicroZoi v2 is experimental.** `configs/microzoi_v2.json` is a proposed recipe (QK-norm, separate
  feed-forward dropout, AdamW with warm-up and cosine decay, bf16, EMA), not a trained model. It has not been
  run end to end or compared with the first generation. All released models and caches are first-generation
  MicroZoi, which is what the library builds by default. A v2 trunk needs its own caches and newly trained
  heads; caches and heads record the MicroZoi version, and a mismatch is refused.
