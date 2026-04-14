"""Tests for the core quantification algorithm."""

import math
import tempfile
from pathlib import Path

import polars as pl

from glycomsquant.config import (
    ComparisonConfig,
    ConditionDef,
    ModificationDef,
    QuantConfig,
    SampleReplicate,
)
from glycomsquant.fasta import _extract_accession
from glycomsquant.quant import (
    CoveringPeptide,
    ModStats,
    _compute_stats,
    build_condition_lfq,
    determine_candidate_residues,
    find_candidate_sites,
    get_sample_columns,
    merge_lfq_dataframes,
    quantify_site,
)


class TestComputeStats:
    def test_single_value(self):
        mean, median, sem, stdev = _compute_stats([0.5])
        assert mean == 0.5
        assert median == 0.5
        assert sem == 0.0
        assert stdev == 0.0

    def test_multiple_values(self):
        mean, median, sem, stdev = _compute_stats([0.2, 0.4, 0.6])
        assert abs(mean - 0.4) < 1e-10
        assert abs(median - 0.4) < 1e-10
        assert stdev > 0
        assert sem > 0

    def test_empty(self):
        mean, median, sem, stdev = _compute_stats([])
        assert math.isnan(mean)
        assert math.isnan(median)

    def test_even_count_median(self):
        mean, median, sem, stdev = _compute_stats([0.1, 0.2, 0.3, 0.4])
        assert abs(median - 0.25) < 1e-10


class TestFindCandidateSites:
    def test_basic(self):
        proteins = {"P1": "ANCTSKR"}
        candidates = {"N": [203.079]}
        sites = find_candidate_sites(proteins, candidates, site_filter_regex=None)
        assert sites == {"P1": [2]}

    def test_multiple_residues(self):
        proteins = {"P1": "NACCNSK"}
        candidates = {"N": [203.079]}
        sites = find_candidate_sites(proteins, candidates, site_filter_regex=None)
        assert sites == {"P1": [1, 5]}

    def test_regex_filter(self):
        proteins = {"P1": "ANCTSNPSK"}
        candidates = {"N": [203.079]}
        sites = find_candidate_sites(proteins, candidates, site_filter_regex=r"(N[^P][ST])")
        assert sites == {"P1": [2]}

    def test_no_match(self):
        proteins = {"P1": "AAAAAA"}
        candidates = {"N": [203.079]}
        sites = find_candidate_sites(proteins, candidates, site_filter_regex=None)
        assert sites == {}


class TestQuantifySite:
    def _mod_names(self):
        return ["Unmodified", "HexNAc"]

    def test_simple_two_peptides_summed(self):
        covering = [
            CoveringPeptide(bare_sequence="NCSHK", mod_name="Unmodified", intensities=[100.0, 200.0, 150.0]),
            CoveringPeptide(bare_sequence="NCSHK", mod_name="HexNAc", intensities=[300.0, 400.0, 350.0]),
        ]
        stats = quantify_site(covering, self._mod_names(), num_samples=3, sum_across_samples=True)
        assert abs(stats["Unmodified"].avg_proportion - 0.3) < 1e-10
        assert abs(stats["HexNAc"].avg_proportion - 0.7) < 1e-10
        assert stats["Unmodified"].num_measurements == 1
        assert stats["HexNAc"].raw_proportions == [0.7]

    def test_simple_two_peptides_per_sample(self):
        covering = [
            CoveringPeptide(bare_sequence="NCSHK", mod_name="Unmodified", intensities=[100.0, 200.0, 0.0]),
            CoveringPeptide(bare_sequence="NCSHK", mod_name="HexNAc", intensities=[300.0, 200.0, 0.0]),
        ]
        stats = quantify_site(covering, self._mod_names(), num_samples=3, sum_across_samples=False)
        assert abs(stats["Unmodified"].avg_proportion - 0.375) < 1e-10
        assert abs(stats["HexNAc"].avg_proportion - 0.625) < 1e-10
        assert stats["Unmodified"].num_measurements == 2
        # Raw proportions: sample0=0.25, sample1=0.5
        assert len(stats["Unmodified"].raw_proportions) == 2

    def test_multiple_groups(self):
        covering = [
            CoveringPeptide(bare_sequence="NCSHK", mod_name="Unmodified", intensities=[100.0]),
            CoveringPeptide(bare_sequence="NCSHK", mod_name="HexNAc", intensities=[300.0]),
            CoveringPeptide(bare_sequence="RNCSHKL", mod_name="Unmodified", intensities=[200.0]),
            CoveringPeptide(bare_sequence="RNCSHKL", mod_name="HexNAc", intensities=[200.0]),
        ]
        stats = quantify_site(covering, self._mod_names(), num_samples=1, sum_across_samples=True)
        assert abs(stats["Unmodified"].avg_proportion - 0.375) < 1e-10
        assert stats["Unmodified"].num_measurements == 2

    def test_no_coverage(self):
        stats = quantify_site([], self._mod_names(), num_samples=3, sum_across_samples=True)
        assert math.isnan(stats["Unmodified"].avg_proportion)
        assert stats["Unmodified"].num_measurements == 0
        assert stats["Unmodified"].raw_proportions == []


class TestExtractAccession:
    def test_uniprot_format(self):
        assert _extract_accession(">sp|P12345|PROT_HUMAN desc") == "P12345"

    def test_simple_format(self):
        assert _extract_accession(">MyProtein some description") == "MyProtein"

    def test_trembl_format(self):
        assert _extract_accession(">tr|Q99999|Q99999_HUMAN") == "Q99999"


class TestMergeLfqDataframes:
    def test_single_df(self):
        df = pl.DataFrame({
            "peptide": ["AAA"], "charge": [2], "proteins": ["P1"],
            "q_value": [0.01], "score": [1.0], "spectral_angle": [0.9],
            "sample1.mzML": [100.0],
        })
        result = merge_lfq_dataframes([df])
        assert result.shape == df.shape

    def test_merge_two_dfs(self):
        df1 = pl.DataFrame({
            "peptide": ["AAA", "BBB"], "charge": [2, 3], "proteins": ["P1", "P1"],
            "q_value": [0.01, 0.01], "score": [1.0, 1.0], "spectral_angle": [0.9, 0.9],
            "sample1.mzML": [100.0, 200.0],
        })
        df2 = pl.DataFrame({
            "peptide": ["AAA", "CCC"], "charge": [2, 2], "proteins": ["P1", "P1"],
            "q_value": [0.01, 0.01], "score": [1.0, 1.0], "spectral_angle": [0.9, 0.9],
            "sample2.mzML": [300.0, 400.0],
        })
        result = merge_lfq_dataframes([df1, df2])
        assert "sample1.mzML" in result.columns
        assert "sample2.mzML" in result.columns
        assert len(result) == 3  # AAA, BBB, CCC

    def test_duplicate_column_raises(self):
        df1 = pl.DataFrame({
            "peptide": ["AAA"], "charge": [2], "proteins": ["P1"],
            "q_value": [0.01], "score": [1.0], "spectral_angle": [0.9],
            "same_name.mzML": [100.0],
        })
        df2 = pl.DataFrame({
            "peptide": ["BBB"], "charge": [3], "proteins": ["P1"],
            "q_value": [0.01], "score": [1.0], "spectral_angle": [0.9],
            "same_name.mzML": [200.0],
        })
        try:
            merge_lfq_dataframes([df1, df2])
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Duplicate" in str(e)


class TestBuildConditionLfq:
    def test_single_tech_rep(self):
        df = pl.DataFrame({
            "peptide": ["AAA"], "charge": [2], "proteins": ["P1"],
            "q_value": [0.01], "score": [1.0], "spectral_angle": [0.9],
            "file1.mzML": [100.0], "file2.mzML": [200.0],
        })
        cond = ConditionDef(
            name="Ctrl",
            samples=(
                SampleReplicate(name="Bio1", technical_replicates=("file1.mzML",)),
                SampleReplicate(name="Bio2", technical_replicates=("file2.mzML",)),
            ),
        )
        result_df, bio_cols = build_condition_lfq(df, cond)
        assert bio_cols == ["Ctrl__Bio1", "Ctrl__Bio2"]
        assert result_df["Ctrl__Bio1"][0] == 100.0
        assert result_df["Ctrl__Bio2"][0] == 200.0

    def test_multi_tech_rep_averaging(self):
        df = pl.DataFrame({
            "peptide": ["AAA"], "charge": [2], "proteins": ["P1"],
            "q_value": [0.01], "score": [1.0], "spectral_angle": [0.9],
            "tech1.mzML": [100.0], "tech2.mzML": [300.0],
        })
        cond = ConditionDef(
            name="Ctrl",
            samples=(
                SampleReplicate(name="Bio1", technical_replicates=("tech1.mzML", "tech2.mzML")),
            ),
        )
        result_df, bio_cols = build_condition_lfq(df, cond)
        assert bio_cols == ["Ctrl__Bio1"]
        assert result_df["Ctrl__Bio1"][0] == 200.0  # mean(100, 300)

    def test_tech_rep_zero_treated_as_null(self):
        df = pl.DataFrame({
            "peptide": ["AAA"], "charge": [2], "proteins": ["P1"],
            "q_value": [0.01], "score": [1.0], "spectral_angle": [0.9],
            "tech1.mzML": [0.0], "tech2.mzML": [300.0],
        })
        cond = ConditionDef(
            name="Ctrl",
            samples=(
                SampleReplicate(name="Bio1", technical_replicates=("tech1.mzML", "tech2.mzML")),
            ),
        )
        result_df, bio_cols = build_condition_lfq(df, cond)
        # 0.0 treated as null, so mean is just 300
        assert result_df["Ctrl__Bio1"][0] == 300.0


class TestGetSampleColumns:
    def test_filters_meta(self):
        df = pl.DataFrame({
            "peptide": ["A"], "charge": [2], "proteins": ["P"],
            "q_value": [0.01], "score": [1.0], "spectral_angle": [0.9],
            "sample1.mzML": [100.0], "sample2.mzML": [200.0],
        })
        assert get_sample_columns(df) == ["sample1.mzML", "sample2.mzML"]


class TestConfigParsing:
    def test_basic_config(self):
        import yaml
        config_data = {
            "sage_dirs": ["/tmp/test"],
            "output_dir": "/tmp/out",
            "modifications": [
                {"name": "Unmodified", "mass": None},
                {"name": "HexNAc", "mass": 203.079},
            ],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            f.flush()
            config = QuantConfig.from_yaml(Path(f.name))

        assert len(config.sage_dirs) == 1
        assert config.comparison is None
        assert len(config.modifications) == 2

    def test_comparison_config(self):
        import yaml
        config_data = {
            "sage_dirs": ["/tmp/test"],
            "output_dir": "/tmp/out",
            "modifications": [
                {"name": "Unmodified", "mass": None},
                {"name": "HexNAc", "mass": 203.079},
            ],
            "comparison": {
                "conditions": [
                    {
                        "name": "Control",
                        "samples": [
                            {"name": "Bio1", "technical_replicates": ["c1.mzML", "c2.mzML"]},
                            {"name": "Bio2", "technical_replicates": ["c3.mzML"]},
                        ],
                    },
                    {
                        "name": "Treatment",
                        "samples": [
                            {"name": "Bio1", "technical_replicates": ["t1.mzML"]},
                            {"name": "Bio2", "technical_replicates": ["t2.mzML"]},
                        ],
                    },
                ],
            },
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            f.flush()
            config = QuantConfig.from_yaml(Path(f.name))

        assert config.comparison is not None
        assert len(config.comparison.conditions) == 2
        assert config.comparison.conditions[0].name == "Control"
        assert len(config.comparison.conditions[0].samples) == 2
        assert config.comparison.all_sample_columns() == {"c1.mzML", "c2.mzML", "c3.mzML", "t1.mzML", "t2.mzML"}

    def test_comparison_requires_two_conditions(self):
        import yaml
        config_data = {
            "sage_dirs": ["/tmp/test"],
            "output_dir": "/tmp/out",
            "modifications": [{"name": "Unmodified", "mass": None}, {"name": "X", "mass": 1.0}],
            "comparison": {
                "conditions": [
                    {"name": "Only", "samples": [{"name": "B1", "technical_replicates": ["f.mzML"]}]},
                ],
            },
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            f.flush()
            try:
                QuantConfig.from_yaml(Path(f.name))
                assert False, "Should have raised ValueError"
            except ValueError as e:
                assert "at least 2" in str(e)
