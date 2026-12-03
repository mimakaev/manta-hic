"""
Turnkey Manta inference (``nn/inference.py``) -- see docs/INFERENCE.md.

:class:`MantaInference` ties a trained Manta checkpoint (a "head") to a :class:`CachedMicrozoiFetcher` and
hides the padding / windowing / reverse-complement bookkeeping. Two calls cover almost everything:

    infer = MantaInference("head.pth", fetcher, target="observed.bhic.h5")
    pred = infer.predict("chr1", 20_000_256)                       # wild type: [channels, n_bins, n_bins] O/E
    maps, names = infer.predict_mutations("chr1", 20_000_256, {"WT": [], "dE": [("inactivate", p1, p2)]})
    obs = infer.target("chr1", 20_000_256)                         # observed O/E for the same window

Underneath sit the spec layers for sweeps: :meth:`MantaInference.infer` / :meth:`infer_grouped` (one head)
and :func:`infer_heads` (many heads sharing one activation fetch).

The checkpoint is self-describing (written by :func:`manta_hic.nn.manta.save_manta_checkpoint`): resolution,
``n_bins``, ``bins_pad``, channel names, genome and held-out folds all come from its ``config``. A head is
valid only with the activation cache of its own genome and fold set; a mismatch is rejected at construction.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import torch

from manta_hic.io.banded import BandedHicFile
from manta_hic.nn.manta import Manta
from manta_hic.nn.specs import BIN_BP, Spec, build_specs, random_backgrounds
from manta_hic.ops.hic_ops import adaptive_coarsegrain_torch, create_expected_matrix
from manta_hic.ops.tensor_ops import torch_device_type

DEFAULT_RUNS = 4  # cached MicroZoi runs averaged by default (runs 0..3, or all of them in a smaller cache)


def heldout_folds_from_config(cfg) -> tuple[int, ...] | None:
    """The Borzoi folds a head held out of training, as a sorted tuple (``()`` = trained on every fold), or
    ``None`` when the checkpoint does not say. Read from ``config["heldout_folds"]``, else derived from the
    recorded ``train_meta`` validation/test folds (``val_fold == -1`` means no holdout)."""
    if cfg.get("heldout_folds") is not None:
        return tuple(sorted(int(f) for f in cfg["heldout_folds"]))
    meta = cfg.get("train_meta") or {}
    if "val_fold" not in meta:
        return None
    if int(meta["val_fold"]) < 0:
        return ()
    return tuple(sorted({int(meta["val_fold"]), int(meta["test_fold"])} - {-1}))


class MantaInference:
    """
    Predict Hi-C maps from a trained Manta model + a MicroZoi activation fetcher.

    Parameters
    ----------
    checkpoint : str | os.PathLike | dict
        A self-describing ``saved_model.pth`` (or an already-loaded ``{"state_dict", "config"}`` dict) written by
        :func:`manta_hic.nn.manta.save_manta_checkpoint`. Its ``config`` supplies resolution, ``n_bins``,
        ``bins_pad``, ``output_channels``, ``genome`` and channel names. A ``target`` whose genome disagrees
        with the checkpoint's is rejected.
    fetcher : CachedMicrozoiFetcher
        Supplies activations; must cover the queried chromosome/genome (and hold a fasta handle for mutations).
    device : str
        Device to run on (e.g. ``"cuda:0"``).
    channel_names : list[str] | None
        Override the per-output-channel names (else the checkpoint's, else the ``target`` file's shortnames).
    target : BandedHicFile | str | os.PathLike | None
        Optional banded file with the observed maps, enabling :meth:`target` / :meth:`is_eligible`; its resolution
        and channel count are checked against the model.
    model_params : dict | None
        Override the ``Manta`` architecture kwargs (else taken from the checkpoint's ``config``).
    check_compat : bool
        Reject a fetcher whose genome or held-out folds disagree with the checkpoint's (default). The check
        is skipped for whichever side does not record the property. Pass ``False`` only to pair a head with
        another fold set's cache on purpose -- such predictions are not what the head was trained for.
    """

    def __init__(
        self,
        checkpoint,
        fetcher,
        *,
        device: str = "cuda:0",
        channel_names: list[str] | None = None,
        target=None,
        model_params: dict | None = None,
        check_compat: bool = True,
    ):
        obj = (
            checkpoint
            if isinstance(checkpoint, dict)
            else torch.load(checkpoint, map_location=device, weights_only=True)
        )

        self.target_file = None
        if target is not None:
            self.target_file = BandedHicFile(target) if isinstance(target, (str, bytes, os.PathLike)) else target

        # self-describing checkpoint (save_manta_checkpoint): its config is authoritative
        state, cfg = obj["state_dict"], obj["config"]
        th, resolution = int(cfg["tower_height"]), int(cfg["resolution"])
        n_bins, bins_pad = int(cfg["n_bins"]), int(cfg["bins_pad"])
        output_channels = int(cfg["output_channels"])
        config_channel_names = cfg.get("channel_names")
        self.genome = cfg.get("genome")  # the genome the model was trained on (None for older checkpoints)
        legacy = bool(cfg.get("legacy", False))  # old checkpoints carry a BatchNorm in the 2D tower
        model_params = model_params or cfg.get("model_params")

        self.model = (
            Manta(
                n_bins=n_bins,
                bins_pad=bins_pad,
                tower_height=th,
                output_channels=output_channels,
                legacy=legacy,
                **(model_params or {}),
            )
            .to(device)
            .eval()
        )
        # ``freqs_cis`` used to be a persistent per-layer buffer; it is now a non-persistent buffer recomputed
        # identically at init, so drop those keys (present only in old checkpoints) to load the rest strictly.
        state = {k: v for k, v in state.items() if not k.endswith("freqs_cis")}
        self.model.load_state_dict(state)

        if self.target_file is not None:
            if self.target_file.resolution != resolution:
                raise ValueError(
                    f"target resolution {self.target_file.resolution} bp != model resolution {resolution} bp "
                    f"(tower_height {th})"
                )
            if self.target_file.n_channels != output_channels:
                raise ValueError(
                    f"target has {self.target_file.n_channels} channels but the model outputs {output_channels}"
                )
            if self.genome is not None and self.target_file.genome != self.genome:
                raise ValueError(f"target genome {self.target_file.genome!r} != model genome {self.genome!r}")

        # Manta heads are tied to the MicroZoi that produced their training activations. Checkpoints and caches
        # without a version are first-generation; fetchers that don't read a cache (no attribute) are not checked.
        self.microzoi_version = int(cfg.get("microzoi_version", 1))
        cache_version = getattr(fetcher, "microzoi_version", None)
        if cache_version is not None and cache_version != self.microzoi_version:
            raise ValueError(
                f"cache holds MicroZoi version {cache_version} activations but this Manta model was trained on "
                f"version {self.microzoi_version}"
            )

        self.heldout_folds = heldout_folds_from_config(cfg)
        if check_compat:
            cache_genome = getattr(fetcher, "genome", None)
            if self.genome is not None and cache_genome is not None and cache_genome != self.genome:
                raise ValueError(f"cache genome {cache_genome!r} != model genome {self.genome!r}")
            cache_folds = getattr(fetcher, "heldout_folds", None)
            if self.heldout_folds is not None and cache_folds is not None:
                if set(cache_folds) != set(self.heldout_folds):
                    raise ValueError(
                        f"this head held out folds {list(self.heldout_folds) or 'none'} but the cache was built "
                        f"with the MicroZoi that held out {list(cache_folds) or 'none'}; a head is valid only "
                        f"with the cache of its own fold set (check_compat=False overrides)"
                    )

        self.fetcher = fetcher
        self.resolution = resolution
        self.device = device
        self.n_bins = int(n_bins)
        self.bins_pad = int(bins_pad)
        self.output_channels = output_channels
        self.channel_names = (
            channel_names or config_channel_names or (self.target_file.shortnames if self.target_file else None)
        )

    # -- geometry ---------------------------------------------------------------------------------- #
    def fetch_span(self, start_bp: int, window_bins: int | None = None) -> tuple[int, int]:
        """``(lo_bp, hi_bp)`` of the activations the model reads for the map window starting at ``start_bp``:
        the window itself plus ``bins_pad`` bins of context on each side."""
        map_end = start_bp + self._window(window_bins) * self.resolution
        return start_bp - self.bins_pad * self.resolution, map_end + self.bins_pad * self.resolution

    def _window(self, window_bins) -> int:
        """Validated model window in bins: ``n_bins`` by default, or a smaller even size. Heads are trained on
        windows of several sizes up to ``n_bins``, so a smaller window is a valid (and faster) input."""
        if window_bins is None:
            return self.n_bins
        window_bins = int(window_bins)
        if window_bins % 2 or not 0 < window_bins <= self.n_bins:
            raise ValueError(f"window_bins must be even and at most the model's n_bins {self.n_bins}")
        return window_bins

    def _check_start(self, start_bp):
        if start_bp % BIN_BP:
            raise ValueError(
                f"start_bp {start_bp} is not a multiple of {BIN_BP} bp (the MicroZoi activation grid); "
                f"round it, e.g. start_bp // {BIN_BP} * {BIN_BP}"
            )

    def _resolve_runs(self, runs) -> list[int]:
        """``runs`` (``None`` | count | explicit indices) -> list of cached run indices, validated."""
        n_avail = getattr(self.fetcher, "N_runs", None)  # sequence fetchers have no runs
        if runs is None:
            return list(range(min(DEFAULT_RUNS, int(n_avail)))) if n_avail is not None else [0]
        idx = list(range(int(runs))) if isinstance(runs, (int, np.integer)) else [int(r) for r in runs]
        if not idx:
            raise ValueError("runs must name at least one cached run")
        if n_avail is not None and (min(idx) < 0 or max(idx) >= int(n_avail)):
            bad = max(idx) if max(idx) >= int(n_avail) else min(idx)
            raise ValueError(f"run {bad} requested but the cache holds runs 0..{int(n_avail) - 1}")
        return idx

    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Model forward on a ``[B, in_channels, L]`` activation batch -> ``[B, channels, n, n]`` float32, in
        the batch's native orientation. Transfer-then-cast (``.to(device).float()``): casting first would
        widen the float16 activations on the CPU and double the transfer."""
        with torch.autocast(torch_device_type(self.device)):
            return self.model(batch.to(self.device).float()).float()

    # -- wild type: one call ------------------------------------------------------------------------ #
    @torch.no_grad()
    def predict(self, chrom, start_bp, *, n_bins=None, runs=None, rc="average", shifts=(0,)):
        """
        Predict the wild-type O/E map of ``[start_bp, start_bp + n_bins * resolution)``. Deterministic.

        Three levels of averaging, all in linear O/E:

        - **runs**: the activations of the cached MicroZoi runs are averaged and the head runs once on their
          mean. ``runs=None`` uses runs ``0..3`` (all of them in a smaller cache); an int ``k`` uses
          ``0..k-1``; a sequence names the runs.
        - **strands** (``rc``): ``"average"`` (default) also runs the head on the reverse-complement
          activations, flips that map back and averages; ``False`` is forward only, ``True`` reverse only
          (returned forward-oriented).
        - **placements** (``shifts``, in Hi-C bins): a region smaller than the model window is centred in it,
          and the window is slid by each shift; the maps are averaged. Every placement must contain the
          region: ``n_bins + 2 * max|shift| <= model n_bins``.

        ``n_bins=None`` returns the whole model window, which admits only ``shifts=(0,)``. ``start_bp`` must
        be a multiple of 256 bp; the returned map's bin grid starts there.

        Returns ``[channels, n_bins, n_bins]`` float32 on ``device``.
        """
        self._check_start(start_bp)
        res, nb = self.resolution, self.n_bins
        n_out = nb if n_bins is None else int(n_bins)
        run_idx = self._resolve_runs(runs)
        try:
            orients = {False: (False,), True: (True,), "average": (False, True)}[rc]
        except (KeyError, TypeError):
            raise ValueError(f"rc must be False, True or 'average', got {rc!r}") from None
        off0 = (nb - n_out) // 2
        acc = None
        for s in shifts:
            off = off0 + int(s)
            if off < 0 or off + n_out > nb:
                raise ValueError(f"a {n_out}-bin region does not fit the {nb}-bin model window at shift {s}")
            fs, fe = self.fetch_span(start_bp - off * res)
            for reverse in orients:
                acts = self.fetcher.fetch(chrom, fs, fe, reverse=reverse, run_idx=run_idx, device=self.device)
                m = self._forward(acts.unsqueeze(0))[0]
                if reverse:
                    m = torch.flip(m, dims=(-2, -1))  # RC map -> forward orientation
                m = m[:, off : off + n_out, off : off + n_out]
                acc = m if acc is None else acc + m
        return acc / (len(shifts) * len(orients))

    # -- spec layer (L2): maps from specs ------------------------------------------------------------ #
    def resolve_channels(self, channels: Sequence[int | str] | None) -> tuple[list[int], list]:
        """Map a spec's ``channels`` (``None`` | indices | names) to ``(index list, name list)``."""
        if channels is None:
            idx = list(range(self.output_channels))
        elif all(isinstance(c, str) for c in channels):
            lut = {n: i for i, n in enumerate(self.channel_names or [])}
            unknown = [c for c in channels if c not in lut]
            if unknown:
                raise ValueError(f"unknown channel name(s) {unknown}; this model has {self.channel_names}")
            idx = [lut[c] for c in channels]
        else:
            idx = [int(c) for c in channels]
        names = [self.channel_names[i] if self.channel_names else i for i in idx]
        return idx, names

    def fetch_activations(self, specs: list[Spec], *, window_bins: int | None = None) -> list[torch.Tensor]:
        """The specs' activations for this model's window geometry (L1), one ``[in_channels, L]`` tensor per
        spec on ``device``. ``window_bins`` selects a model window smaller than ``n_bins``."""
        return self.fetcher.fetch_activations_batch(
            specs,
            resolution=self.resolution,
            n_bins=self._window(window_bins),
            bins_pad=self.bins_pad,
            device=self.device,
        )

    @torch.no_grad()
    def maps_from_activations(self, specs: list[Spec], acts, *, batch_size: int = 4) -> list[torch.Tensor]:
        """
        Head forward on already-fetched activations: one forward-oriented, channel-sliced map per spec.

        ``acts`` is the list :meth:`fetch_activations` returns, or those tensors stacked into one
        ``[len(specs), in_channels, L]`` float tensor on ``device`` (stack once to run several heads on the
        same activations; :func:`infer_heads` does that). Reverse-complement specs are flipped back to
        forward here, so everything downstream can ignore orientation.
        """
        out = []
        for i in range(0, len(specs), batch_size):
            chunk = acts[i : i + batch_size]
            maps = self._forward(chunk if isinstance(chunk, torch.Tensor) else torch.stack(chunk))
            for spec, m in zip(specs[i : i + batch_size], maps):
                if spec.bg.reverse:
                    m = torch.flip(m, dims=(-2, -1))
                out.append(m[self.resolve_channels(spec.channels)[0]].contiguous())
        return out

    @torch.no_grad()
    def infer(
        self, specs: list[Spec], *, batch_size: int = 4, window_bins: int | None = None
    ) -> tuple[list[torch.Tensor], list]:
        """
        Predict a forward-oriented map per spec: activations -> head -> RC flip -> channel slice.

        Returns ``(maps, names)``: ``maps`` a list of ``[C, n_bins, n_bins]`` tensors on ``device`` (one per
        spec, in input order); ``names`` the channel names of the first spec (the specs normally share a
        channel selection). Use this when you want every map; use :meth:`infer_grouped` to average over a
        big sweep without holding every map.

        ``window_bins`` runs the model on a window smaller than ``n_bins`` (maps are then
        ``[C, window_bins, window_bins]``, starting at each spec's ``map_start_bp``): less context, but faster,
        and what a sweep centred on small elements typically wants.
        """
        acts = self.fetch_activations(specs, window_bins=window_bins)
        maps = self.maps_from_activations(specs, acts, batch_size=batch_size)
        return maps, (self.resolve_channels(specs[0].channels)[1] if specs else [])

    @torch.no_grad()
    def infer_grouped(
        self, specs: list[Spec], group_by: Sequence[str], *, batch_size: int = 4, window_bins: int | None = None
    ) -> list[tuple[dict, torch.Tensor, list]]:
        """
        Average maps over a sweep, streaming so memory is O(#groups), not O(#specs).

        Processes one :class:`Background` at a time (so each cache read happens once and the whole sweep is
        never materialized) and folds each forward-oriented map into an accumulator keyed by the spec's
        ``group_by`` tags. Everything not in ``group_by`` (runs, tile shifts, orientation, realizations) is
        averaged over. ``group_by=[]`` averages everything into one map.

        Returns ``[(key, mean_map, names), ...]`` sorted by key, where ``key`` is a dict of the ``group_by``
        tags and ``mean_map`` is ``[C, n_bins, n_bins]`` on ``device`` (``window_bins`` as in :meth:`infer`).
        """
        by_bg = {}  # Background -> its specs; groups the reads so each is done once, and lets us stream
        for spec in specs:
            by_bg.setdefault(spec.bg, []).append(spec)

        accum = {}  # group key -> [sum_map, count, names]
        for bg_specs in by_bg.values():
            acts = self.fetch_activations(bg_specs, window_bins=window_bins)
            maps = self.maps_from_activations(bg_specs, acts, batch_size=batch_size)
            for spec, m in zip(bg_specs, maps):
                key = tuple((k, spec.tags.get(k)) for k in group_by)
                if key in accum:
                    accum[key][0] += m
                    accum[key][1] += 1
                else:
                    accum[key] = [m.clone(), 1, self.resolve_channels(spec.channels)[1]]
        out = []
        for key in sorted(accum, key=str):  # deterministic group order
            total, count, names = accum[key]
            out.append((dict(key), total / count, names))
        return out

    # -- mutations: one call ------------------------------------------------------------------------- #
    @torch.no_grad()
    def predict_mutations(
        self,
        chrom: str,
        start_bp: int,
        conditions: dict[str, list],
        *,
        runs=None,
        max_shift_bins: int = 100,
        rc: bool | str = "average",
        backgrounds: str = "matched",
        channels: Sequence[int | str] | None = None,
        rng_seed: int | None = None,
        batch_size: int = 4,
        window_bins: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], list]:
        """
        Predict one averaged, forward-oriented map per condition for the model window at ``start_bp``.

        ``conditions`` maps a name to a list of length-preserving edits (``[]`` = wild type); see
        docs/INFERENCE.md for the edit tuples. Each condition is predicted on a set of *backgrounds* -- one
        per cached run (``runs``, as in :meth:`predict`) and orientation (``rc``), each with its own random
        shift of the recomputed tiles (up to ``max_shift_bins`` MicroZoi bins) and its own realization of
        random edits -- and the maps are averaged in linear O/E.

        - ``backgrounds="matched"`` (default): every condition shares each background, so within a
          background two conditions differ only where their edits differ. Compare the returned maps directly.
        - ``backgrounds="random"``: each condition draws its own backgrounds. Nothing is synchronized, so
          the spread across conditions shows the model's run-to-run variability, not an edit's effect.

        Unlike :meth:`predict`, which averages activations over runs and calls the head once, this calls the
        head once per background and averages maps; the two wild types agree to well within the difference
        between single runs. ``rng_seed`` makes the shifts and realizations reproducible. ``window_bins`` runs
        the model on a window smaller than ``n_bins`` (as in :meth:`infer`).

        Returns ``(maps, names)``: ``maps`` a dict ``{name: [C, n_bins, n_bins]}`` on ``device``, ``names``
        the channel names.
        """
        self._check_start(start_bp)
        if not isinstance(conditions, dict):
            raise TypeError("conditions must be a dict {name: [edits]}; use [] for wild type")
        conditions = {k: list(v or []) for k, v in conditions.items()}
        if any(conditions.values()) and getattr(self.fetcher, "fasta_open", None) is None:
            raise ValueError("mutations need the reference sequence: build the fetcher with fasta_open=...")
        try:
            reverse = {False: False, True: True, "average": "both"}[rc]
        except (KeyError, TypeError):
            raise ValueError(f"rc must be False, True or 'average', got {rc!r}") from None

        rng = np.random.default_rng(rng_seed)
        kw = dict(runs=self._resolve_runs(runs), rng=rng, reverse=reverse, max_shift_bp=int(max_shift_bins) * BIN_BP)
        fasta = self.fetcher.fasta_open
        if backgrounds == "matched":
            superset = {m for muts in conditions.values() for m in muts}
            bgs = random_backgrounds(chrom, start_bp, mutations_superset=superset, **kw)
            specs = build_specs(bgs, conditions, rng=rng, fasta=fasta, channels=channels)
        elif backgrounds == "random":
            specs = []
            for name, muts in conditions.items():
                bgs = random_backgrounds(chrom, start_bp, mutations_superset=set(muts), **kw)
                specs += build_specs(bgs, {name: muts}, rng=rng, fasta=fasta, channels=channels)
        else:
            raise ValueError(f"backgrounds must be 'matched' or 'random', got {backgrounds!r}")

        groups = self.infer_grouped(specs, ["mutation_set"], batch_size=batch_size, window_bins=window_bins)
        maps = {key["mutation_set"]: m for key, m, _ in groups}
        return maps, (groups[0][2] if groups else [])

    # -- observed target (needs a banded file) ------------------------------- #
    def is_eligible(self, chrom, start_bp, *, max_bad_fraction=0.1, fold=None) -> bool:
        """O(1) check that the observed window is a clean training/eval target (requires a ``target`` file)."""
        if self.target_file is None:
            raise ValueError("no target file attached; pass target=… to check eligibility")
        return self.target_file.is_eligible(chrom, start_bp, self.n_bins, max_bad_fraction=max_bad_fraction, fold=fold)

    @torch.no_grad()
    def target(self, chrom, start_bp, *, n_bins=None, observed_over_expected=True, adaptive_coarsegrain=False):
        """
        Observed Hi-C map of ``[start_bp, start_bp + n_bins * resolution)`` (default: the model window) from
        the banded ``target`` file, as ``[output_channels, n, n]`` -- the counterpart of :meth:`predict`.

        With ``observed_over_expected`` (default) the map is divided by the per-arm distance expectation via
        :func:`create_expected_matrix` (matching the training target and the model's output convention);
        otherwise raw balanced counts are returned. With ``adaptive_coarsegrain`` the observed-over-expected map
        is additionally smoothed by :func:`adaptive_coarsegrain_torch` (pooling sparse pixels using the raw
        counts) -- this is the exact form the model is scored against and the cleanest thing to plot next to a
        prediction (view it as ``log2``). Returns ``None`` if no target file is attached.
        """
        if self.target_file is None:
            return None
        if adaptive_coarsegrain and not observed_over_expected:
            raise ValueError("adaptive_coarsegrain=True requires observed_over_expected=True")
        hic, weight, exp = self.target_file.get_window(chrom, start_bp, int(n_bins or self.n_bins))
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(self.device).float()
        snippet, expmat = create_expected_matrix(t(hic), t(weight), t(exp))
        if not observed_over_expected:
            return snippet[0]
        ooe = torch.where(expmat > 0, snippet / expmat.clamp_min(1e-9), torch.zeros_like(snippet))
        if adaptive_coarsegrain:
            ooe = adaptive_coarsegrain_torch(ooe, snippet)  # raw (balanced) counts drive the pooling
        return ooe[0]


def infer_heads(heads: list[MantaInference], specs: list[Spec], *, batch_size: int = 4, window_bins: int | None = None):
    """
    Run several heads on the same specs with one activation fetch -- the sweep workhorse.

    Fetching (cache read + MicroZoi recompute for mutated specs) dominates a mutation sweep and does not
    depend on the head, so heads that share a fetcher, resolution and window geometry reuse it: the
    activations are fetched and stacked once, and each head runs on them.

    A generator: yields, per head in ``heads`` order, the list of forward-oriented, channel-sliced maps (one
    per spec). Each head's maps are computed when its turn comes, so reduce them (to a score, a mean, ...)
    before advancing and only one head's maps are in memory at a time::

        for head, maps in zip(heads, infer_heads(heads, specs)):
            scores[head.name] = reduce(torch.stack(maps))

    ``window_bins`` runs the heads on a window smaller than their ``n_bins`` (see :meth:`MantaInference.infer`).
    """
    first = heads[0]
    for h in heads[1:]:
        if h.fetcher is not first.fetcher or (h.resolution, h.n_bins, h.bins_pad) != (
            first.resolution,
            first.n_bins,
            first.bins_pad,
        ):
            raise ValueError("infer_heads needs heads that share one fetcher, resolution, n_bins and bins_pad")
    if not specs:
        return
    with torch.no_grad():
        acts = torch.stack(first.fetch_activations(specs, window_bins=window_bins)).to(first.device).float()
    for h in heads:
        yield h.maps_from_activations(specs, acts, batch_size=batch_size)
