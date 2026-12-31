from .config import BACKENDS


def add_extract_arguments(parser):
    parser.add_argument("file_path", type=str, help="Path to the Kraken output file")
    parser.add_argument("output_path", type=str, help="Path to output directory")
    parser.add_argument("db_dir", type=str, help="Directory containing ETE3 taxonomy database ")

    parser.add_argument(
        "--rows-per-chunk", type=int, default=20000, help="Rows per DataFrame chunk for pools"
    )
    parser.add_argument(
        "--max-bins-per-seq",
        type=int,
        default=None,
        help="Max bins per (seq_id, taxon) (default: None)",
    )
    parser.add_argument("--shard-size", type=int, default=4096, help="Samples per shard (.pt)")
    parser.add_argument(
        "--target-length",
        type=int,
        default=0,
        help="Resample time to this length for shards (0 = pad to shard max)",
    )
    parser.add_argument(
        "--to-dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
        help="Stored dtype for shard tensor",
    )
    parser.add_argument(
        "--min-tax-kmers",
        type=int,
        default=10,
        help="Minimum k-mers assigned to a taxon for it to be considered",
    )
    parser.add_argument(
        "--threads", type=int, default=0, help="Number of worker processes (0=auto)"
    )

    parser.add_argument("--backend", choices=BACKENDS, help="Feature backend (default cpu)")
    parser.add_argument("--packed-batch-size", type=int, help="Maximum packed records per batch")
    parser.add_argument("--packed-pair-limit", type=int, help="Maximum candidate-observation pairs")
    parser.add_argument("--batch-policy", choices=("expanded", "legacy", "audit"))
    parser.add_argument("--batch-diagnostics", action="store_true")
