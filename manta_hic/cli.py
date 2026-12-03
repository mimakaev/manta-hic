"""The ``manta_hic`` command line: ``io`` (build inputs), ``train``, ``infer`` (genome-wide export)."""

import click

from .nn.save_cooler import save_cooler_cli, zoomify_mcool_cli
from .nn.train_manta import train_manta_click
from .nn.train_microzoi import train_microzoi


def _parse_folds(text):
    """``"1,2"`` -> ``(1, 2)``; ``"none"`` -> ``()``; ``None`` -> ``None`` (unrecorded)."""
    if text is None:
        return None
    return () if text.strip().lower() == "none" else tuple(int(x) for x in text.split(","))


@click.command(name="fill-cache", context_settings={"show_default": True})
@click.option("--cache-path", "-c", type=click.Path(), required=True, help="Output activation cache (.h5).")
@click.option("--modfile", "-m", type=click.Path(exists=True), required=True, help="MicroZoi checkpoint (.pth).")
@click.option("--fasta", "-f", type=click.Path(exists=True), required=True, help="Reference FASTA (indexed).")
@click.option("--genome", "-g", required=True, help="Genome the FASTA is for (hg38/mm10); stored in the cache.")
@click.option(
    "--heldout-folds",
    default=None,
    help="Borzoi folds the MicroZoi checkpoint held out of training, e.g. '1,2', or 'none' for a model trained "
    "on every fold. Stored in the cache so a Manta head of another fold set is refused. Omit to leave unrecorded.",
)
@click.option("--device", "-d", default="cuda:0", help="Torch device.")
@click.option("--batch-size", "-b", default=4, help="MicroZoi tiles per forward (~3.5 GB of GPU memory each).")
@click.option(
    "--chrom",
    type=str,
    multiple=True,
    default=["#", "chrX"],
    help="Chromosomes to process (repeatable); '#' = every chr<number> in the FASTA.",
)
@click.option(
    "--params-file",
    "-p",
    type=click.Path(exists=True),
    help="MicroZoi params JSON, only for a non-default architecture (e.g. configs/microzoi_v2.json).",
)
@click.option("--n-runs", "-n", default=16, help="Stochastic runs to store (each: own shift, crop, tile offset).")
@click.option("--crop-mha-range", "-r", type=(int, int), default=(640, 1024), help="Tile crop range, bins.")
@click.option("--max-shift-bp", default=128, help="Maximum sub-bin shift of a run, bp.")
@click.option("--n-channels", default=1024 + 8, help="Activation channels (1024 trunk + 8 positional).")
def fill_cache(
    cache_path,
    modfile,
    fasta,
    genome,
    heldout_folds,
    device,
    batch_size,
    chrom,
    params_file,
    n_runs,
    crop_mha_range,
    max_shift_bp,
    n_channels,
):
    """Build a MicroZoi activation cache: run MicroZoi over every chromosome, N_RUNS times, both strands."""
    from .nn.fill_cache import populate_microzoi_cache

    populate_microzoi_cache(
        cache_path,
        modfile=modfile,
        fasta=fasta,
        genome=genome,
        chroms=chrom,
        heldout_folds=_parse_folds(heldout_folds),
        params_file=params_file,
        N_runs=n_runs,
        crop_mha_range=crop_mha_range,
        max_shift_bp=max_shift_bp,
        batch_size=batch_size,
        n_channels=n_channels,
        device=device,
    )


@click.command(name="subsample-cache", context_settings={"show_default": True})
@click.argument("src", type=click.Path(exists=True))
@click.argument("dst", type=click.Path())
@click.option("--n-runs", "-n", default=4, help="Keep the first N runs.")
@click.option("--runs", default=None, help="Comma-separated run indices to keep instead, e.g. 0,5,10,15.")
@click.option("--chrom", multiple=True, help="Keep only these chromosomes (repeatable; default all).")
def subsample_cache_cli(src, dst, n_runs, runs, chrom):
    """Copy activation cache SRC to DST keeping only some runs and/or chromosomes (no recompression)."""
    from .nn.fill_cache import subsample_cache

    picked = [int(x) for x in runs.split(",")] if runs else n_runs
    subsample_cache(src, dst, runs=picked, chroms=list(chrom) or None)
    click.echo(f"wrote {dst}")


@click.command(name="make-banded", context_settings={"show_default": True})
@click.argument("coolers", nargs=-1, required=True)
@click.option("--name", "-n", "names", multiple=True, required=True, help="Channel name, one per cooler, in order.")
@click.option("--output", "-o", type=click.Path(), required=True, help="Output .bhic.h5 file.")
@click.option("--genome", "-g", required=True, help="Genome of the coolers (hg38/mm10).")
@click.option("--resolution", "-r", type=int, required=True, help="Bin size of the coolers, bp.")
@click.option("--group-name", default=None, help="Dataset name recorded in the file (default: output stem).")
@click.option("--nproc", "-p", default=8, help="Processes for the expected computation.")
@click.option("--dry-run", is_flag=True, help="Validate the inputs and print a summary; write nothing.")
def make_banded(coolers, names, output, genome, resolution, group_name, nproc, dry_run):
    """Convert balanced COOLERS (one per channel, same bin grid; URIs like x.mcool::resolutions/2048) into the
    banded .bhic.h5 file a Manta head trains on."""
    import os

    from .io.banded_write import coolers_to_banded

    if len(names) != len(coolers):
        raise click.UsageError(f"{len(coolers)} coolers but {len(names)} --name options")
    group_name = group_name or os.path.basename(output).split(".")[0]
    result = coolers_to_banded(
        list(coolers),
        list(names),
        output,
        genome=genome,
        resolution=resolution,
        group_name=group_name,
        nproc=nproc,
        dry_run=dry_run,
    )
    click.echo(result)


@click.group()
def cli():
    """manta-hic: predict Hi-C contact maps from DNA sequence."""


@cli.group()
def train():
    """Train a Manta head (on an activation cache) or the MicroZoi trunk."""


train.add_command(train_microzoi)
train.add_command(train_manta_click)


@cli.group()
def io():
    """Build the inputs: activation caches and banded Hi-C training files."""


io.add_command(fill_cache)
io.add_command(subsample_cache_cli)
io.add_command(make_banded)


@cli.group()
def infer():
    """Genome-wide prediction to cooler files."""


infer.add_command(save_cooler_cli)
infer.add_command(zoomify_mcool_cli)


if __name__ == "__main__":
    cli()
