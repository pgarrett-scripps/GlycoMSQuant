"""CLI entry point for GlycoMSQuant."""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glycomsquant",
        description="Quantify PTM site occupancy from Sage LFQ results.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration file",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.config.is_file():
        print(f"Error: Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    from .config import QuantConfig

    config = QuantConfig.from_yaml(args.config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded config: {len(config.modifications)} modifications, "
          f"{len(config.sage_dirs)} Sage dir(s), "
          f"comparison={'enabled' if config.comparison else 'disabled'}")

    # Validate Sage dirs
    for sage_dir in config.sage_dirs:
        if not sage_dir.is_dir():
            print(f"Error: Sage directory not found: {sage_dir}", file=sys.stderr)
            sys.exit(1)

    # Load Sage results from all dirs
    from sagerpy import SageResults

    sage_results_list = [SageResults(d) for d in config.sage_dirs]
    sage_config = sage_results_list[0].config

    # Load and merge LFQ DataFrames
    from .quant import get_sample_columns, merge_lfq_dataframes

    lfq_dfs = []
    for sr in sage_results_list:
        lfq = sr.get_lfq_results().filter_q(config.q_value_threshold)
        lfq_dfs.append(lfq.df)

    combined_df = merge_lfq_dataframes(lfq_dfs)
    all_sample_columns = get_sample_columns(combined_df)
    print(f"Loaded LFQ data: {len(combined_df)} peptides, {len(all_sample_columns)} total samples")

    # Validate comparison sample columns exist in the data
    if config.comparison:
        referenced_cols = config.comparison.all_sample_columns()
        missing = referenced_cols - set(all_sample_columns)
        if missing:
            print(f"Error: Comparison references sample columns not found in LFQ data: {missing}",
                  file=sys.stderr)
            sys.exit(1)

    # Parse FASTA
    from .fasta import parse_fasta

    fasta_path = Path(sage_config.database.fasta)
    if not fasta_path.is_file():
        print(f"Error: FASTA file not found: {fasta_path}", file=sys.stderr)
        sys.exit(1)

    protein_sequences = parse_fasta(fasta_path)
    print(f"Loaded FASTA: {len(protein_sequences)} proteins")

    # Phase 1: Aggregated site quantification (always runs)
    from .quant import quantify_all_sites

    site_results = quantify_all_sites(
        lfq_df=combined_df,
        protein_sequences=protein_sequences,
        config=config,
        sage_variable_mods=sage_config.database.variable_mods,
        sage_static_mods=sage_config.database.static_mods,
        sample_columns=all_sample_columns,
    )
    print(f"Quantified {len(site_results)} candidate sites")

    from .io_output import write_comparison_tsv, write_site_tsv

    site_tsv_path = config.output_dir / "site_quantification.tsv"
    write_site_tsv(site_results, config, site_tsv_path)
    print(f"Wrote: {site_tsv_path}")

    # Phase 2: Condition comparison (if enabled)
    if config.comparison:
        from .comparison import compare_conditions
        from .quant import build_condition_lfq

        mod_names = [m.name for m in config.modifications]
        condition_results: dict[str, list] = {}

        for cond in config.comparison.conditions:
            cond_df, bio_rep_cols = build_condition_lfq(combined_df, cond)
            print(f"Condition '{cond.name}': {len(cond.samples)} bio replicates, "
                  f"{sum(len(s.technical_replicates) for s in cond.samples)} tech rep files")

            cond_site_results = quantify_all_sites(
                lfq_df=cond_df,
                protein_sequences=protein_sequences,
                config=config,
                sage_variable_mods=sage_config.database.variable_mods,
                sage_static_mods=sage_config.database.static_mods,
                sample_columns=bio_rep_cols,
                sum_intensities_across_samples=False,
            )

            condition_results[cond.name] = cond_site_results

            cond_tsv = config.output_dir / f"site_quantification_{cond.name}.tsv"
            write_site_tsv(cond_site_results, config, cond_tsv)
            print(f"Wrote: {cond_tsv}")

        # Pairwise comparisons
        cond_names = [c.name for c in config.comparison.conditions]
        for name_a, name_b in itertools.combinations(cond_names, 2):
            comparisons = compare_conditions(
                site_results_a=condition_results[name_a],
                site_results_b=condition_results[name_b],
                condition_name_a=name_a,
                condition_name_b=name_b,
                mod_names=mod_names,
            )

            comp_tsv = config.output_dir / f"comparison_{name_a}_vs_{name_b}.tsv"
            write_comparison_tsv(comparisons, comp_tsv)
            n_sig = sum(1 for c in comparisons if c.adjusted_p_value < 0.05)
            print(f"Wrote: {comp_tsv} ({n_sig} significant at FDR<0.05)")

    print("Done.")


if __name__ == "__main__":
    main()
