"""L2 orchestration tests (CPU, no model/cache): RC-flip to canonical forward, channel slicing, and the
streaming group-average in ``infer`` / ``infer_grouped``. The Manta forward itself is validated on GPU."""

import pytest
import torch

from manta_hic.nn.inference import MantaInference, heldout_folds_from_config, infer_heads
from manta_hic.nn.manta import MANTA_PRESETS
from manta_hic.nn.specs import Spec, background_for

RES = 256
MAP = 1000 * RES  # bin-aligned map start


def _stub_inference(output_channels=3, names=("a", "b", "c"), n=4):
    """A MantaInference with __init__ skipped and the fetcher + model stubbed. The stub model writes an
    ASYMMETRIC map (so a flip is detectable) whose value is the mean of the activations, and the stub fetcher
    returns one activation tensor per spec whose value is the spec's ``value`` tag."""
    m = object.__new__(MantaInference)
    m.resolution, m.n_bins, m.bins_pad, m.device = RES, n, 1, "cpu"
    m.output_channels, m.channel_names = output_channels, list(names)

    class _Fetcher:
        N_runs = 4
        fasta_open = object()  # only its presence matters here (inactivate needs no reference)

        def __init__(self):
            self.seen = set()  # distinct Backgrounds fetched (to check matched vs random)

        def fetch_activations_batch(self, specs, **kw):
            self.seen.update(s.bg for s in specs)
            return [torch.full((2, 6), float(s.tags.get("value", 0))) for s in specs]

    def _model(batch):  # [b, Cin, L] -> [b, C, n, n]
        out = torch.zeros(batch.shape[0], output_channels, n, n)
        for i in range(batch.shape[0]):
            out[i, :, 0, 1] = batch[i].mean()  # a single off-diagonal entry -> asymmetric
        return out

    m.fetcher = _Fetcher()
    m.model = _model
    return m, n


def test_l2_rc_flip_to_forward():
    m, n = _stub_inference()
    fwd = Spec(bg=background_for("chr1", MAP, run_idx=0, reverse=False), tags={"value": 1})
    rev = Spec(bg=background_for("chr1", MAP, run_idx=0, reverse=True), tags={"value": 1})
    maps, names = m.infer([fwd, rev])
    assert names == ["a", "b", "c"]
    # both come from the same native map; the reverse spec's is flipped back to forward
    assert torch.equal(maps[1], torch.flip(maps[0], dims=(-2, -1)))
    assert not torch.equal(maps[1], maps[0])  # asymmetric -> the flip actually did something


def test_l2_channel_slice():
    m, n = _stub_inference()
    s = Spec(bg=background_for("chr1", MAP, run_idx=0), channels=("b",), tags={"value": 1})
    maps, names = m.infer([s])
    assert names == ["b"] and maps[0].shape == (1, n, n)


def test_l2_infer_grouped_averages_over_backgrounds():
    m, n = _stub_inference()
    specs = [
        Spec(bg=background_for("chr1", MAP, run_idx=run), tags={"mutation_set": cond, "value": val})
        for run in range(4)
        for cond, val in [("wt", 10.0), ("mut", 20.0)]
    ]
    groups = m.infer_grouped(specs, ["mutation_set"])
    assert [g[0]["mutation_set"] for g in groups] == ["mut", "wt"]  # sorted by key
    by = {g[0]["mutation_set"]: g[1] for g in groups}
    # each group is the mean over its 4 runs of the constant value it was tagged with
    assert torch.allclose(by["wt"][:, 0, 1], torch.full((3,), 10.0))
    assert torch.allclose(by["mut"][:, 0, 1], torch.full((3,), 20.0))


def test_l2_infer_grouped_applies_rc_flip():
    m, n = _stub_inference()
    # a single reverse spec: infer_grouped must flip its (native) map back to forward before accumulating,
    # so the stub's asymmetric entry moves from native [0,1] to the flipped position [n-1, n-2].
    s = Spec(bg=background_for("chr1", MAP, run_idx=0, reverse=True), tags={"cond": "x", "value": 5.0})
    ((key, mean_map, _),) = m.infer_grouped([s], ["cond"])
    assert key == {"cond": "x"}
    assert torch.allclose(mean_map[:, n - 1, n - 2], torch.full((3,), 5.0))
    assert torch.allclose(mean_map[:, 0, 1], torch.zeros(3))


def test_l3_matched_shares_backgrounds_random_does_not():
    m, _ = _stub_inference()
    E = ("inactivate", 1_000_000, 1_000_300)
    conds = {"wt": [], "dE": [E]}
    # matched: 2 runs x both orientations = 4 backgrounds, SHARED across the 2 conditions
    m.fetcher.seen = set()
    maps, _ = m.predict_mutations("chr1", MAP, conds, runs=2, rc="average", backgrounds="matched", rng_seed=0)
    assert set(maps) == {"wt", "dE"}
    assert len(m.fetcher.seen) == 4
    # random: each condition draws its own -> 8 distinct backgrounds
    m.fetcher.seen = set()
    m.predict_mutations("chr1", MAP, conds, runs=2, rc="average", backgrounds="random", rng_seed=0)
    assert len(m.fetcher.seen) == 8


def test_l3_conditions_must_be_a_dict():
    m, _ = _stub_inference()
    with pytest.raises(TypeError):
        m.predict_mutations("chr1", MAP, [[], [("inactivate", 1_000_000, 1_000_300)]], runs=1, rc=False)


def test_l3_rejects_more_runs_than_cached_and_unaligned_start():
    m, _ = _stub_inference()
    with pytest.raises(ValueError, match="runs"):
        m.predict_mutations("chr1", MAP, {"wt": []}, runs=5)  # stub cache holds 4
    with pytest.raises(ValueError, match="256"):
        m.predict_mutations("chr1", MAP + 100, {"wt": []}, runs=1)


def test_unknown_channel_name_is_a_clear_error():
    m, _ = _stub_inference()
    with pytest.raises(ValueError, match="unknown channel"):
        m.resolve_channels(["nope"])


# -- predict(): the wild-type recipe -------------------------------------------------------------------- #
def _stub_predict(n=8, pad=1):
    """``predict`` on stubs: the fetcher returns a constant tensor tagged with (window start, strand, runs);
    the model writes that tag into an asymmetric entry of an ``n x n`` map plus a per-bin ramp."""
    m = object.__new__(MantaInference)
    m.resolution, m.n_bins, m.bins_pad, m.device = RES, n, pad, "cpu"
    m.output_channels, m.channel_names = 1, ["a"]
    calls = []

    class _Fetcher:
        N_runs = 6

        def fetch(self, chrom, fs, fe, reverse=False, run_idx=None, device="cpu"):
            calls.append((fs, reverse, tuple(run_idx)))
            return torch.full((2, 4), float(fs // RES))  # value = window start, in bins

    def _model(batch):
        out = torch.zeros(batch.shape[0], 1, n, n)
        for i in range(batch.shape[0]):
            start_bin = batch[i].mean() + pad  # fetch span starts ``pad`` bins before the map
            out[i, 0] = (start_bin + torch.arange(n))[:, None] * torch.ones(n)  # value = absolute row bin
        return out

    m.fetcher, m.model = _Fetcher(), _model
    return m, calls


def test_predict_is_deterministic_and_uses_fixed_runs():
    m, calls = _stub_predict()
    a = m.predict("chr1", MAP, rc=False)
    assert torch.equal(a, m.predict("chr1", MAP, rc=False))
    assert {c[2] for c in calls} == {(0, 1, 2, 3)}  # default: runs 0..3, never a random draw
    calls.clear()
    m.predict("chr1", MAP, runs=[5, 2], rc="average")
    assert [c[1:] for c in calls] == [(False, (5, 2)), (True, (5, 2))]
    with pytest.raises(ValueError, match="runs"):
        m.predict("chr1", MAP, runs=7)


def test_predict_subregion_is_centred_and_shift_invariant_in_position():
    m, calls = _stub_predict(n=8)
    # 4-bin region: centred at offset 2; every placement must return rows at the region's own absolute bins
    region_rows = MAP // RES + torch.arange(4.0)
    for shifts in [(0,), (-2, 0, 2)]:
        calls.clear()
        out = m.predict("chr1", MAP, n_bins=4, rc=False, shifts=shifts)
        assert out.shape == (1, 4, 4)
        assert torch.allclose(out[0, :, 0], region_rows)
        assert len(calls) == len(shifts)
    with pytest.raises(ValueError, match="does not fit"):
        m.predict("chr1", MAP, n_bins=4, shifts=(3,))
    with pytest.raises(ValueError, match="does not fit"):
        m.predict("chr1", MAP, shifts=(1,))  # the full window admits no shift


def test_predict_reverse_is_flipped_back():
    m, _ = _stub_predict(n=4)
    fwd = m.predict("chr1", MAP, rc=False)
    rev = m.predict("chr1", MAP, rc=True)
    assert torch.equal(rev, torch.flip(fwd, dims=(-2, -1)))
    assert torch.allclose(m.predict("chr1", MAP, rc="average"), 0.5 * (fwd + rev))


# -- several heads on one activation fetch --------------------------------------------------------------- #
def test_infer_heads_fetches_once_and_matches_infer():
    a, n = _stub_inference()
    b, _ = _stub_inference()
    b.fetcher = a.fetcher  # heads must share the fetcher
    b_model = b.model
    b.model = lambda batch: 2 * b_model(batch)
    fetches = []
    orig = a.fetcher.fetch_activations_batch
    a.fetcher.fetch_activations_batch = lambda specs, **kw: (fetches.append(len(specs)), orig(specs, **kw))[1]
    specs = [
        Spec(bg=background_for("chr1", MAP, run_idx=r, reverse=rev), tags={"value": r + 1.0})
        for r in range(3)
        for rev in (False, True)
    ]
    maps_a, maps_b = infer_heads([a, b], specs, batch_size=4)
    assert fetches == [len(specs)]
    for x, y, ref in zip(maps_a, maps_b, a.infer(specs)[0]):
        assert torch.equal(x, ref) and torch.equal(y, 2 * ref)
    c, _ = _stub_inference()  # its own fetcher -> refused
    with pytest.raises(ValueError, match="share"):
        list(infer_heads([a, c], specs))


def test_window_bins_reaches_the_fetch_and_is_validated():
    m, n = _stub_inference()
    seen = []
    orig = m.fetcher.fetch_activations_batch
    m.fetcher.fetch_activations_batch = lambda specs, **kw: (seen.append(kw["n_bins"]), orig(specs, **kw))[1]
    s = Spec(bg=background_for("chr1", MAP, run_idx=0), tags={"value": 1})
    m.infer([s])
    m.infer([s], window_bins=2)
    assert seen == [n, 2]
    assert m.fetch_span(MAP, 2) == (MAP - RES, MAP + 3 * RES)
    for bad in (3, n + 2):
        with pytest.raises(ValueError, match="window_bins"):
            m.infer([s], window_bins=bad)


# -- head <-> cache compatibility -------------------------------------------------------------------------- #
def test_heldout_folds_from_config():
    assert heldout_folds_from_config({"heldout_folds": [7, 0]}) == (0, 7)
    assert heldout_folds_from_config({"train_meta": {"val_fold": 1, "test_fold": 2}}) == (1, 2)
    assert heldout_folds_from_config({"train_meta": {"val_fold": -1, "test_fold": -1}}) == ()
    assert heldout_folds_from_config({"train_meta": {"lr": 1e-4}}) is None
    assert heldout_folds_from_config({}) is None


def _tiny_checkpoint(tmp_path, **save_kw):
    from manta_hic.nn.manta import manta_from_preset, save_manta_checkpoint

    kw = dict(n_bins=16, bins_pad=4, output_channels=2, tower_height=2)
    model = manta_from_preset("nano", **kw)
    path = tmp_path / "head.pth"
    save_manta_checkpoint(model, path, model_params=dict(MANTA_PRESETS["nano"]), **save_kw)
    return path


class _Cache:
    def __init__(self, genome=None, heldout_folds=None):
        self.genome, self.heldout_folds, self.microzoi_version, self.N_runs = genome, heldout_folds, 1, 4


def test_head_rejects_cache_of_another_genome_or_fold_set(tmp_path):
    path = _tiny_checkpoint(tmp_path, genome="hg38", heldout_folds=(1, 2))
    MantaInference(path, _Cache("hg38", (1, 2)), device="cpu")  # matching: fine
    MantaInference(path, _Cache(), device="cpu")  # cache records nothing: not checked
    with pytest.raises(ValueError, match="genome"):
        MantaInference(path, _Cache("mm10", (1, 2)), device="cpu")
    with pytest.raises(ValueError, match="fold"):
        MantaInference(path, _Cache("hg38", (3, 4)), device="cpu")
    with pytest.raises(ValueError, match="fold"):
        MantaInference(path, _Cache("hg38", ()), device="cpu")  # an 'all' cache is a different fold set too
    assert MantaInference(path, _Cache("hg38", (3, 4)), device="cpu", check_compat=False).heldout_folds == (1, 2)


def test_package_root_exports():
    import manta_hic

    assert manta_hic.MantaInference is MantaInference
    assert manta_hic.infer_heads is infer_heads
    assert {"CachedMicrozoiFetcher", "BandedHicFile", "build_specs"} <= set(dir(manta_hic))
