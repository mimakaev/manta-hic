"""
Utilities for working with DNA sequences, including fast onehot and reverse complement functions.
"""

from typing import Optional

import numpy as np
import pysam

from manta_hic.ops.kshuffle import k_let_shuffle


def open_fasta_chromsizes(
    in_fasta,
    chroms=("#", "chrX"),
):
    """
    Opens a genome fasta file, or takes a pysam.FastaFile like object, and returns open file and chromsizes.

    Parameters
    ----------
    in_fasta : str or pysam.FastaFile (or compatible)
        Path to the genome fasta file or an open pysam.FastaFile object.
    chroms : Iterable, optional
        Chromosome names. Default is ["#", "chrX"] where "#" is all the numeric chromosomes chr{number}.

    Returns
    -------
    pysam.FastaFile, dict
        An open pysam.FastaFile object and a dictionary of chromosome sizes.
    """
    # Open the genome FASTA file if a path is provided
    if isinstance(in_fasta, str):
        genome_open = pysam.FastaFile(in_fasta)
    else:
        genome_open = in_fasta

    # Fetch all chromosome names and sizes
    all_chroms = genome_open.references
    chromsizes = {chrom: genome_open.get_reference_length(chrom) for chrom in all_chroms}

    # Filter chromosomes based on `chroms`
    filtered_chromsizes = {}
    for chrom in chroms:
        if chrom == "#":
            # Handle numeric chromosomes like chr1, chr2, ..., chr22
            numeric_chroms = [f"chr{i}" for i in range(1, 23)]
            for c in numeric_chroms:
                if c in chromsizes:
                    filtered_chromsizes[c] = chromsizes[c]
        else:
            # Handle explicitly specified chromosomes
            if chrom in chromsizes:
                filtered_chromsizes[chrom] = chromsizes[chrom]
            else:
                raise ValueError(f"Chromosome {chrom} not found in the genome.")

    return genome_open, filtered_chromsizes


# precomputing the array for the onehot encoding
ar = np.zeros(256, dtype=np.int32) + 4  # 4 for unknown characters - last row is discarded
ar[np.array(["ACGTacgt"], dtype="S").view(np.int8)] = np.array([0, 1, 2, 3, 0, 1, 2, 3])


def onehot_turbo(
    seq_string: str,
    mutate: Optional[list[tuple[str, int, str] | tuple[str, int, int]]] = None,
) -> np.ndarray:
    """
    A turbocharged make one hot function. Possibly the fastest you can do without Cython
    (will buy you a drink if you beat it). Uses coding ACGT as rows 0123, so reverse complement is just flipping.

    Other characters are treated as N, with is (0,0,0,0) (not 0.25).

    Parameters
    ----------

    seq_string : str
        A string containing the DNA sequence.
    mutate : list of tuples, optional
        Length-preserving edits in string coordinates: ("replace", position, sequence),
        ("invert", position, position2) or ("shuffle[1-9]", position, position2). Default is None.

    Returns
    -------
    np.array

    """
    if not seq_string:
        return np.empty((0, 4), dtype=bool)

    np_string = np.array([seq_string], dtype="S").view(dtype="S1")
    if mutate:
        for m in mutate:
            if m[0] == "replace":
                np_string[m[1] : m[1] + len(m[2])] = np.array([m[2]], dtype="S").view(dtype="S1")
            elif m[0] == "invert":
                seq_rc = reverse_complement(seq_string[m[1] : m[2]])
                np_string[m[1] : m[2]] = np.array([seq_rc], dtype="S").view(dtype="S1")
            elif "shuffle" in m[0]:
                if m[0] == "shuffle":
                    shuffle_by = 2
                else:  # xtract shuffle out of "shuffle2" etc.
                    shuffle_by = int(m[0].split("shuffle")[1])
                start, end = m[1], m[2]
                seq_to_shuffle = seq_string[start:end].encode()
                shuffled_seq = k_let_shuffle(seq_to_shuffle, shuffle_by).decode()
                assert len(shuffled_seq) == end - start
                np_string[start:end] = np.array([shuffled_seq], dtype="S").view(dtype="S1")
            else:
                raise ValueError(f"Unknown mutation type {m[0]}.")

    np_int = np_string.view(np.int8)
    N = len(np_int)
    new_onehot = np.zeros((N, 5), dtype=bool)  # last row is discarded
    # put_along_axis is faster than fancy indexing
    np.put_along_axis(new_onehot, ar[np_int][:, None], True, axis=1)
    return new_onehot[:, :4]


def make_seq_1hot(
    genome_open: pysam.FastaFile,
    chrm: str,
    start: int,
    end: int,
    reverse: bool = False,
    mutate: Optional[list[tuple[str, int, str] | tuple[str, int, int]]] = None,
) -> np.ndarray:
    """
    Fetches a sequence from a genome and converts it to one-hot encoding.

    Parameters
    ----------
    genome_open : pysam.FastaFile
        An open pysam.FastaFile object.
    chrm : str
        Chromosome name.
    start : int
        Start position of the sequence.
    end : int
        End position of the sequence.
    reverse : bool, optional
        If True, the sequence is reverse complemented. Default is False.
    mutate : list of tuples, optional
        Length-preserving edits in genomic coordinates: ("replace", pos, seq), ("invert", pos1, pos2)
        or ("shuffle[1..9]", pos1, pos2). Default is None. ("inactivate", pos1, pos2) is a random op that
        :func:`freeze_mutations` turns into a "replace" first.

    Notes
    -----
    Shuffling preserves exact k-let counts (see :mod:`manta_hic.ops.kshuffle`). Shuffle2 is dinucleotide
    shuffling (most frequent), so "shuffle" is a shorthand for "shuffle2". Edits that change the sequence
    length (insertions, deletions) are not supported: the activation cache is a fixed genomic bin grid.

    """

    seq_len = end - start

    if end < 0:
        seq_dna = "N" * (end - start)
    else:
        seq_dna = genome_open.fetch(chrm, max(start, 0), end)
        if start < 0:
            seq_dna = "N" * (-start) + seq_dna
        if len(seq_dna) < seq_len:
            seq_dna += "N" * (seq_len - len(seq_dna))

    # making sure mutations are not beyond the sequence, and making positions relative

    mutate_new = []
    if mutate:
        for m in mutate:
            if m[0] == "replace":
                if m[1] < start:
                    raise ValueError(f"Mutation position {m[1]} is before the sequence start {start}.")
                if m[1] + len(m[2]) > end:
                    raise ValueError(f"Mutation position {m[1]} is beyond the sequence end {end}.")
                mutate_new.append(("replace", m[1] - start, m[2]))
            elif m[0] == "invert" or "shuffle" in m[0]:
                if m[1] < start or m[2] > end:
                    raise ValueError(f"Mutation positions {m[1]} and {m[2]} are beyond the sequence.")
                mutate_new.append((m[0], m[1] - start, m[2] - start))
            else:
                raise ValueError(
                    f"Unknown mutation type {m[0]!r} (random ops must be frozen first, see freeze_mutations; "
                    f"length-changing edits are not supported)."
                )

    seq_1hot = onehot_turbo(seq_dna, mutate=mutate_new)

    assert len(seq_1hot) == seq_len, f"Expected length {seq_len}, got {len(seq_1hot)}"

    if reverse:
        return seq_1hot[::-1, ::-1].astype(np.float32)
    return seq_1hot.astype(np.float32)


# Precompute the complement mapping using NumPy arrays
_complement_array = np.zeros(128, dtype=np.uint8) + ord("N")  # other letters -> N
for i, j in zip(b"ACGTacgtN", b"TGCAtgcaN"):
    _complement_array[i] = j


def reverse_complement(seq):
    """
    Compute the reverse complement of a DNA sequence.

    Parameters:
    seq (str): A string representing the DNA sequence (only characters A, T, G, C, N).

    Returns:
    str: The reverse complement of the input DNA sequence.
    """
    # Convert the sequence string to a NumPy array of ASCII values
    seq_array = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)

    # Map each nucleotide to its complement
    comp_seq_array = _complement_array[seq_array]

    # Reverse the complemented sequence
    rev_comp_seq_array = comp_seq_array[::-1]

    # Convert the NumPy array back to a string
    return rev_comp_seq_array.tobytes().decode("ascii")


# --------------------------------------------------------------------------- #
# Quiescent ("inert") sequence -- for silencing a regulatory element           #
# --------------------------------------------------------------------------- #
#
# To *inactivate* an element we do NOT scramble its own bases: di/tetra-nucleotide content alone can still
# read as "promoter-like" to Borzoi/MicroZoi. Instead we drop in inert sequence -- a ~4 kb quiescent region
# (no known regulatory elements), tetra-nucleotide-shuffled so it is random but compositionally bland. To
# average over inert realizations, generate a fresh one per sample (pass different rng draws).

_QUIESCENT_4KB = (
    "CTATCTCTTCCCCATTCTGAGTAATGGGAACTCACTTTATTTTGCACATAAATCCAAATACAAGAAGAAGAGGAATGTTAGGCTATGTCTGCAGTACAAATTACCTAGGGAA"
    "AAGAAAATTAAGATGACTTCTAAGGATGAAAAATAATCTTCCCAACAGAGTTCAAAAGGACTCAGAAATGGTCTCTATGGGGAAAGCTTTCATTAAACAGAAAAACATAAAA"
    "GAGGCGACAGTCCTGCCCTGAGAGGGTAATGGCCAATTTGACCTATTAGGTGTTTACTGCATCAAGTTTATTTGTTGCCCTGATTAGAAACCACTAAGGGGACATTGGAAAT"
    "GGGGGAGGACTGTCTAGGCCACAGGCATTCCTTCTAGATTCTGTCTTTTGAGGACTGGTCCCCACACAATGTTTCTAGGGTTGATAAACTCACCTCTTTTGACCTTCAGCCT"
    "TCCCTAGGATGACAGGATATTGAAGGAAATATATATTTGTAGTTGGTGGTAGTGAGGAAAAATATAAGATAAACTTCAGGTGCAATAAAAGGGAGTTGAAGTAGGAACATCC"
    "GAAAATTAATTTCCTGGCTCCAAGTGTTATTGGATTGTAGCTCAACAATCCACTTGGGACATGTTAGAAGCATATCATGGAAAATAGGTGAGCTGAGTGGATGGAAACACCA"
    "AATGATGAGTAATAGAACAATATCTGTATAGGCAAAGATCCTAGTAACCCCTGGATACCTTATTTGTCTGTGTCTATGGTGCAGAAGATTTTATGTTACCTGCTGTCCAGCT"
    "GCCTCAAATGAATCAACTGTTTAGAAAGCTTATTTACATTTTAATAGGAGGCCCAGGCATCTGTTCCCAGCACCTAGTGCCTCCTGCAGCATGCTTGGGGCTGTCCTGGAAG"
    "CTGCTTGTTGATTCCTGCAGGGGCTTGATTGTCTCATCAGATTATTAGAATTAACTGGGCAAAATCAGATTTCAAACTGGATTAAGACATCAAGAAAATGCTGCTGACCAAT"
    "TTCTCTTCTCCCAGATCAGAAAAAAATGCCTATAGATGCAAGATACTTCATAAATGTAAATAATTAACCCTACATATTTGTACATACATTACAATTTACAAAACACTTCTTT"
    "AAATGTTGTGTTTAGATCCATGTGAACTCCTTGTAAAGTAGGCAGAGTATATGTTATTGCACAAATAATCATCTACAGATGAGGAAACCGAGGCTTGATTGCCTAATGTCAC"
    "TAAAGAACAAAGTCAAAGCTAAGTATTCTGACCTCCAGAATACCACTGATATCTAACCCGTAGCCAAGAATACACAAGCATTTTGAAGCTGTGAATGTTTGTCATTACCCTT"
    "CACATTTTCTTTTTCTGTGGGAATGGAAGGTTAAGATGACATTGACTATGATGGTACAGCTCTTTAGAAGGCACTTTGGAAAGTACAGGTTCAGTCATGGTCACAGGCCTGC"
    "AAGAACTTTAATCTGGTTTGGGAATAGACATACAACCATTGAATCTTTCATAACTCTCAAAGGGGATATCTGAATATATGATGAAATGACAGCAGAGATAAAACTACTAGTG"
    "AAATTCCAACTAATAACATGTTATTATGAGCTAGAGAATAAGCAGAAGGTTTTGTCATGAAAGCGTCTCACAAAGATGTGCAGAATGACAGGACTTATGGACAAAGAAGGTA"
    "AGTGGGGTGGGAGATTCCAATGAAGATATAATTTGAGCAAACATATGGAGTGGGCTATATCTTTTAGCACCATAATAATGGGTATTAGAGGCTGAAATGAAACCTGTAGAGT"
    "AGATTTAAGAGAGGTAGCTCTGAAACCAGATTGTTGGAGTTCAAATCTCCATCACTCACTGAGCAAGCTATGTGACAATTTCTCTATCTGTCTCTGGGGATAAGAATAGTAC"
    "CAACCAACCTCACAGAATTTTGTGATGATTAAATGAGATGGTACATTTACAAATCCTTCATTAAAATAGTACCTATACTTAGTTGCCATTTTAAAACAAAACAAAACTGTGT"
    "TATTGGTTTTAAAAAAATGTCAAGAGCTAAGGAGGTGGTTAGATTTGGGAGTATAAATAGAGTGAACATATGATTTTTTATTCAAGTCTTTTAGCCTTTGAAGCGAAAGGAT"
    "CTGCTATTAATGCTTATGCCAGGACAGTAAGTATAGAGCAGTCAATGGCTTGCATAAACCAGGTGTGGTGGCCCTGCATACAGAAAACCTTACTCTAAATTTTCTGTTGTTG"
    "TTTATTCAGACTTCCCAGGTATGTCACAAACTTTCATGATCAGATAGCACTACAGAGGTCAGGATCTTGTAAGCATTTTCCATAATATAATCCAAAGTGTTGAGCTTTGGAT"
    "CAAGAATGTCCAAAAGATAAAGGATCTTAAAGATCACCTAATATTCCTTCTACATTTTCAGTTTTGGAAGGAATCTCATTGAATTCAGGTGCTGACACAATGTCTGTGGTTT"
    "CATTAGGCAACACTTATATAAAGTCCACCTAGAACTGGACAGGAGTAGCCTACACACTCATTGGAGACCATTTTACAGATTTCAAATTATTATGAAAAGTCCAGGGCTTTTT"
    "ATACAGATGAGGAAATGGTTCCAGACTGGCTATGGGCCATATTCAAGATCTCTTAATATCCAGTTTGGTTTGTTTTTAACACAACAGTGTTTCCCAAAATATGTTTTATAGA"
    "ACATGAGTCCTGCAGGATGCTCTGGCAGGGAGGGAGAAAGGGCAAGGAAGACCATGGCTGAATAAGCTTTGGGTATGATGCATATTATGTTATATTTTTGGAAATTCAGATT"
    "ATACACTAAGTACTCTGAGAAGTCCTTGAAAAACAACTTAATCTTGTTCAAAGGAGCATTTCCCATATTTGTTTTACCATGAAACCTTTGTACAATACAAATTAACGTTCCG"
    "CACAATTAGTGTTCTGATGTTACATGCTTTGTAAGGGACTACACTGTATAATTTAGTACGACATGAAGAATTTCCAAACCAGTAAGAAGATGTAAATGGATCATTAGAACAT"
    "TTTTGGCTTTCAAATAGATTTACATGTAGTCATAAAATCAACATCTCTCCAGTCAAATTCATTCTTATGGTTGTTTTATGTACCATATTTAATCAAGCTTATTTTTGTATTT"
    "TTTGCCCAATTAATCATTTTTTCATTATTGAATAGTTTGCTTTAGCTTCTGTCAAAGTAGCAATATTAATAGGATAAAGTAATTCTGGCTCAATTAAATATTGTATAACCAT"
    "GAAAAAAACGGGGAGAAAATACTTTAATATTTATTCAAACCTATAGAGTGATGAGGACTTTTGAATTTTCAAAACAATGGGAGAATTTAGAAAAAGAAAAGGATTAACTGTG"
    "TAAAAATGTTGTATTTTCCCATGTCAAAAAAAGCCAATTTAGGAAATAGTAAAAAGGATTTATAGTTAAATGTGACAGCAAGTGATACCTATGTTAAATAAGGAAATGACTC"
    "ACATAAATAGAAAAAAGGCATACACACTAATAGCAACTACAAAAGTCTCTAAGAGAACAATGGAAAAAGAACCGACGACATGAACAGAGGAAGTAGAAATAGAATGAATAAA"
    "GGTGCCACTTGACTTCCCTACATCCAGCTTCTCTACAGGCCACACTTTCCCCTGTATGCACTGATCCTGCTAAGTCACTTTTCATACACCCCTTTCCACTCTCCATTACAGG"
    "CTGAGTAATGGTCCTGAGTGATCTGCAACCTAGGGCTACAGCACCCACAGGAGCCATCATTAGTTATTTTATAATAGTTTTTGTTCTCTGAAAGGGAACTTCTCCTTATGTC"
    "TACAAGTCTATCGTTCAACTTAGAACCATTCAATTTGCAACACATATTTAAGAGTATATTATATACCAAAAAAGGGACTTTTTGTAGACATAGTGACCTTGGAGTAAACTTC"
    "CTTGTAAGTGTAGCCTTCCAGGTTCCCAGGACTTCAGTGCATGAGCTCATTCAAGAAATAGACCAGGGCCAGCCGCGGTGGCTTACGCCTGTAATCCCAGCACTTTGGGAGA"
    "CTGAGGTGGGCAGATCACAAGGTCAAGAGTTTGAAACCAGCCTGGCCAATATGGTGAAACCTCATCTCTACTAAATATACAAAAATTACCCGGGCATGATGGCACGCACCTG"
    "TAGTCCCTCCTACACAAGAGGCTGAGGCAGAAGAATTGCTTGAACCCAGGAGGTGGAGGTTGCAGTGAGCCACGATCGTGCCACTGCACTCCAGCCTGGGTGATAGAGCGAG"
    "ACTCCATCTCACAAAAAAAAAAAAAAAAAAAAGAGAGAGAGAGAGACACCACATAAAACTTTTATCTCGAACTGTCACCTCTGCTCTCTGTTGGTAGTACTTGATTAGCTTG"
    "CCTTCACATTTCTGGTACTGTCTTATGAAATTTTCACTGTTCATCTTCTGAGAAGACATAAGCCCCTGGTAACATGAGACAGTCTGTCATCCTCTATCTGAGGCACACATGT"
    "CAATCAATCTTCTCCTATGTTTCCCAGAGAGGGAATTTAATTACATTTCCTGTCTATCTCTGTTATCAATTGCTGCAAAATAAACCACTTCCACATTTTGTGTCTTAAAACA"
    "ACAATTTATTATTATC"
).encode()


def make_quiescent_seq(seq_len: int, rng: np.random.Generator | None = None) -> str:
    """
    A length-``seq_len`` inert DNA string: a quiescent 4 kb region tetra-nucleotide-shuffled and tiled to
    length, then center-cropped. Pass an ``rng`` for a reproducible sequence; ``None`` (the default) draws a
    fresh one -- generate several to average over inert realizations.
    """
    rng = np.random.default_rng() if rng is None else rng
    n_needed = seq_len // len(_QUIESCENT_4KB) + 2
    tiled = "".join(k_let_shuffle(_QUIESCENT_4KB, 4, rng=rng).decode() for _ in range(n_needed))
    st = len(tiled) // 2 - seq_len // 2
    return tiled[st : st + seq_len]


def freeze_mutations(mutations, *, fasta=None, chrom=None, rng=None):
    """
    Resolve the *random* mutation ops to concrete ``("replace", pos, seq)`` tuples, so a spec that carries
    them is deterministic (a matched pair / an N-way average reuses the exact same edit). Freeze several times
    (different ``rng`` draws) to average over realizations of a random op.

    - ``("inactivate", p1, p2)`` -> ``("replace", p1, <fresh quiescent seq>)`` (silences an element with inert
      DNA; needs no reference).
    - ``("shuffle[k]", p1, p2)`` -> ``("replace", p1, <k-let shuffle of the reference [p1, p2)>)`` -- needs
      ``fasta`` + ``chrom`` to read the sequence to shuffle. ``"shuffle"`` means k=2.
    - ``("replace", ...)`` and ``("invert", ...)`` are already deterministic and pass through unchanged.

    Returns a tuple of mutations, all length-preserving.
    """
    rng = np.random.default_rng() if rng is None else rng
    out = []
    for m in mutations:
        op = m[0]
        if op == "inactivate":
            lo, hi = m[1], m[2]
            out.append(("replace", lo, make_quiescent_seq(hi - lo, rng=rng)))
        elif op.startswith("shuffle"):
            lo, hi = m[1], m[2]
            k = int(op[len("shuffle") :]) if len(op) > len("shuffle") else 2
            if fasta is None or chrom is None:
                raise ValueError(f"freezing {op!r} needs fasta+chrom to read the reference sequence to shuffle")
            seq = fasta.fetch(chrom, lo, hi).upper().encode()
            out.append(("replace", lo, k_let_shuffle(seq, k, rng=rng).decode()))
        else:  # replace / invert -- already deterministic
            out.append(tuple(m))
    return tuple(out)
