"""CLI entry point for GlycoMSQuant."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glycomsquant",
        description="Quantify PTM site occupancy from Sage LFQ results.",
    )
    parser.add_argument(
        "--sage-dir",
        type=Path,
        required=True,
        help="Path to Sage output directory",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Output directory for TSV files (default: current directory)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Validate paths
    if not args.sage_dir.is_dir():
        print(f"Error: Sage directory not found: {args.sage_dir}", file=sys.stderr)
        sys.exit(1)
    if not args.config.is_file():
        print(f"Error: Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    from .config import QuantConfig

    config = QuantConfig.from_yaml(args.config)
    print(f"Loaded config: {len(config.modifications)} modifications, "
          f"q-value threshold={config.q_value_threshold}")

    # Load Sage results via sagerpy
    from sagerpy import SageResults

    sage_results = SageResults(args.sage_dir)
    sage_config = sage_results.config

    lfq = sage_results.get_lfq_results()
    lfq_filtered = lfq.filter_q(config.q_value_threshold)
    sample_columns = lfq_filtered.sample_columns
    print(f"Loaded LFQ data: {len(lfq_filtered)} peptides, {len(sample_columns)} samples")

    # Parse FASTA
    from .fasta import parse_fasta

    fasta_path = Path(sage_config.database.fasta)
    if not fasta_path.is_file():
        print(f"Error: FASTA file not found: {fasta_path}", file=sys.stderr)
        sys.exit(1)

    protein_sequences = parse_fasta(fasta_path)
    print(f"Loaded FASTA: {len(protein_sequences)} proteins")

    # Run quantification
    from .quant import quantify_all_sites

    site_results = quantify_all_sites(
        lfq_df=lfq_filtered.df,
        protein_sequences=protein_sequences,
        config=config,
        sage_config=sage_config,
        sample_columns=sample_columns,
    )
    print(f"Quantified {len(site_results)} candidate sites")

    # Write output
    from .io_output import write_site_tsv

    site_tsv_path = args.output_dir / "site_quantification.tsv"
    write_site_tsv(site_results, config, site_tsv_path)
    print(f"Wrote site quantification: {site_tsv_path}")


if __name__ == "__main__":
    main()
