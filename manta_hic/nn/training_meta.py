"""
Borzoi training metadata shipped with the package (``manta_hic/data/*.pq``): the training sequences and
their fold assignment for hg38 and mm10, and the target tables. Folds are what "held-out" means throughout
manta-hic: MicroZoi and the Manta heads are trained with the same two folds left out.

The tables are the Borzoi release of December 2023 (the only one at the time; ``version="2023"``): the
``sequences.bed`` of each genome (chrom, start, end, fold) and the first eight columns of ``targets.txt``.
``borzoi_folds.pq`` merges adjacent same-fold sequences into contiguous fold intervals.
"""

import os
from importlib.resources import files

import numpy as np
import polars as pl

seqs_hg38 = pl.read_parquet(os.path.join(files("manta_hic"), "data", "borzoi_seqs_hg38.pq"))
seqs_mm10 = pl.read_parquet(os.path.join(files("manta_hic"), "data", "borzoi_seqs_mm10.pq"))
targs_hg38 = pl.read_parquet(os.path.join(files("manta_hic"), "data", "borzoi_targs_hg38.pq"))
targs_mm10 = pl.read_parquet(os.path.join(files("manta_hic"), "data", "borzoi_targs_mm10.pq"))
fold_df = pl.read_parquet(os.path.join(files("manta_hic"), "data", "borzoi_folds.pq"))

strand_pair_hg38 = targs_hg38["strand_pair"].to_numpy()
strand_pair_mm10 = targs_mm10["strand_pair"].to_numpy()


def get_seqs_targs(genome, version="2023"):
    """
    Returns the sequences and targets for the specified genome and "Borzoi data version" (see top docstring).

    Data is cached in memory on import as it is small, but is rapidly needed for training etc.

    Parameters
    ----------
    genome : str
        The genome to get the sequences and targets for. Can be "hg38" or "mm10".
    version : str
        The version of the genome to get the sequences and targets for. Default is "2023".

    Returns
    -------
    polars.DataFrame, polars.DataFrame
        The sequences and targets for the specified genome.
    """
    if genome == "hg38":
        return seqs_hg38.clone(), targs_hg38.clone()
    elif genome == "mm10":
        return seqs_mm10.clone(), targs_mm10.clone()
    else:
        raise ValueError(f"Genome {genome} not supported. Must be 'hg38' or 'mm10'.")


def get_strand_pair(genome, version="2023"):
    """
    Returns the strand pair for the specified genome and "Borzoi data version".
    """
    if genome == "hg38":
        return np.array(strand_pair_hg38)
    elif genome == "mm10":
        return np.array(strand_pair_mm10)
    else:
        raise ValueError(f"Genome {genome} not supported. Must be 'hg38' or 'mm10'.")


def assign_fold_type(df, val_fold, test_fold, genome, overlap_threshold=0.8, verify_all_present=True):
    """
    Assigns folds to the given dataframe based on the specified validation and test folds.

    Identifies the rows that do not have a corresponding fold in the fold dataframe
    or overlap with multiple fold types (unless the overlap with the fold is above the specified threshold).
    Those rows are labelled with a fold type "discard".

    Names of the assigned "fold_type" are "train", "val", "test", and "discard".

    Parameters
    ----------
    df : polars.DataFrame
        The dataframe containing the data to be assigned folds.
    val_fold : str
        The fold to be used for validation (e.g. "fold3")
    test_fold : str
        The fold to be used for testing (e.g. "fold4").
    genome : str
        The genome identifier to filter the folds.
    overlap_threshold : float
        The minimum fraction of overlap between the fold and the data for it to be assigned the fold type.
        Default is 0.8.
    verify_all_present : bool
        If True, verifies that all 3 fold types are present in the dataframe. Default is True.

    Returns
    -------
    polars.DataFrame
        A dataframe with an additional column 'fold_type', the latter indicating whether each row is part
        of the training, validation, or test set.

    Raises
    ------
    ValueError
        If `val_fold` or `test_fold` are not present in the unique folds of the fold dataframe.
    """

    df = pl.DataFrame(df)

    # check if val_fold and test_fold are present in the fold_df
    unique_folds = fold_df["fold"].unique().to_list()
    if val_fold not in unique_folds or test_fold not in unique_folds:
        raise ValueError(f"Validation fold {val_fold} or test fold {test_fold} not found in {unique_folds}")

    # assign fold_type to the fold_df dataframe
    fold_df_filt = fold_df.filter(pl.col("genome") == genome).with_columns(
        pl.when(pl.col("fold") == val_fold)
        .then(pl.lit("val"))
        .otherwise(pl.when(pl.col("fold") == test_fold).then(pl.lit("test")).otherwise(pl.lit("train")))
        .alias("fold_type")
    )

    # overlap, add overlap length, overlap fraction, filter out rows with multiple fold types
    df_with_folds = (
        df.join_where(
            fold_df_filt,
            pl.col("chrom") == pl.col("chrom_right"),
            pl.col("start") < pl.col("end_right"),
            pl.col("start_right") < pl.col("end"),
            suffix="_right",
        )
        .with_columns(overlap_length=pl.min_horizontal("end", "end_right") - pl.max_horizontal("start", "start_right"))
        .with_columns((pl.col("overlap_length") / (pl.col("end") - pl.col("start"))).alias("overlap_fraction"))
        .filter(
            (pl.col("fold_type").n_unique().over("chrom", "start", "end") == 1)
            | (pl.col("overlap_fraction") > overlap_threshold)
        )
        .sort("overlap_fraction", descending=True)
        .group_by("chrom", "start", "end")
        .agg(pl.col("fold_type").first())
    )

    # verify that all 3 fold types are present
    if verify_all_present:
        assert df_with_folds["fold_type"].n_unique() == 3

    # Join the assignments back into the original dataframe
    df2 = df.join(df_with_folds, on=["chrom", "start", "end"], how="left")
    df2 = df2.with_columns(pl.col("fold_type").fill_null("discard"))

    # verify that dataframes are the same length and starts are the same
    assert len(df) == len(df2)
    assert (df["chrom"].to_numpy() == df2["chrom"].to_numpy()).all()

    return df2
