import re
TOKEN_RE = re.compile(r'(\d+):(\d+)')

def iter_kmer_tokens(kmers_str):
    """
    Yield (taxid:int, count:int) one-by-one from the Kmers string.

    Args:
        kmers_str (str): Kraken2 kmer string

    Yields:
        tuple[int, int]: (taxid, count) pairs extracted from the string
    """
    if not isinstance(kmers_str, str) or not kmers_str:
        return
    for m in TOKEN_RE.finditer(kmers_str):
        yield int(m.group(1)), int(m.group(2))


def add_to_bins(bin_counts_by_bin, bin_size, taxid, count, cur_pos):
    """
    Distribute `count` for `taxid` across fixed-size bins starting at cur_pos

    Mutates bin_counts_by_bin in-place: {bin_idx -> {taxid -> kmer_count}}

    Args:
        bin_counts_by_bin (dict): Dictionary mapping bin index to {taxid: kmer_count}
        bin_size (int): Size of each bin
        taxid (int): Taxonomic ID to distribute
        count (int): Number of k-mers to distribute
        cur_pos (int): Current position (start index for distribution)

    Returns:
        int: The new position after distributing all counts
    """
    pos = cur_pos
    remaining = int(count)
    while remaining > 0:
        bin_idx = pos // bin_size
        offset  = pos %  bin_size
        space   = bin_size - offset
        take    = remaining if remaining <= space else space
        d = bin_counts_by_bin.get(bin_idx)
        if d is None:
            d = {}
            bin_counts_by_bin[bin_idx] = d
        d[taxid] = d.get(taxid, 0) + take
        pos      += take
        remaining -= take
    return pos


