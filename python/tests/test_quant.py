"""Tests for the core quantification algorithm."""

import math

from glycomsquant.config import ModificationDef, QuantConfig
from glycomsquant.fasta import parse_fasta, _extract_accession
from glycomsquant.quant import (
    ModStats,
    _CoveringPeptide,
    _compute_stats,
    determine_candidate_residues,
    find_candidate_sites,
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
        assert sites == {"P1": [2]}  # N at position 2

    def test_multiple_residues(self):
        proteins = {"P1": "NACCNSK"}
        candidates = {"N": [203.079]}
        sites = find_candidate_sites(proteins, candidates, site_filter_regex=None)
        assert sites == {"P1": [1, 5]}

    def test_regex_filter(self):
        proteins = {"P1": "ANCTSNPSK"}
        candidates = {"N": [203.079]}
        # N-X-S/T motif: N at pos 2 has NCT (matches), N at pos 5 has NPS (P blocks)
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
        """Two peptide variants (mod/unmod) with 3 samples, summed mode."""
        covering = [
            _CoveringPeptide(
                bare_sequence="NCSHK",
                mod_name="Unmodified",
                intensities=[100.0, 200.0, 150.0],
            ),
            _CoveringPeptide(
                bare_sequence="NCSHK",
                mod_name="HexNAc",
                intensities=[300.0, 400.0, 350.0],
            ),
        ]
        stats = quantify_site(covering, self._mod_names(), num_samples=3, sum_across_samples=True)

        # Summed: Unmod = 100+200+150 = 450, HexNAc = 300+400+350 = 1050
        # Proportions: Unmod = 450/1500 = 0.3, HexNAc = 1050/1500 = 0.7
        assert abs(stats["Unmodified"].avg_proportion - 0.3) < 1e-10
        assert abs(stats["HexNAc"].avg_proportion - 0.7) < 1e-10
        # Only one group, so one measurement each
        assert stats["Unmodified"].num_measurements == 1
        assert stats["HexNAc"].num_measurements == 1

    def test_simple_two_peptides_per_sample(self):
        """Two peptide variants with 3 samples, per-sample mode."""
        covering = [
            _CoveringPeptide(
                bare_sequence="NCSHK",
                mod_name="Unmodified",
                intensities=[100.0, 200.0, 0.0],
            ),
            _CoveringPeptide(
                bare_sequence="NCSHK",
                mod_name="HexNAc",
                intensities=[300.0, 200.0, 0.0],
            ),
        ]
        stats = quantify_site(covering, self._mod_names(), num_samples=3, sum_across_samples=False)

        # Sample 0: Unmod=100/400=0.25, HexNAc=300/400=0.75
        # Sample 1: Unmod=200/400=0.50, HexNAc=200/400=0.50
        # Sample 2: both 0, skipped
        # avg Unmod = (0.25+0.50)/2 = 0.375
        # avg HexNAc = (0.75+0.50)/2 = 0.625
        assert abs(stats["Unmodified"].avg_proportion - 0.375) < 1e-10
        assert abs(stats["HexNAc"].avg_proportion - 0.625) < 1e-10
        assert stats["Unmodified"].num_measurements == 2
        assert stats["HexNAc"].num_measurements == 2

    def test_multiple_groups(self):
        """Two different peptide sequences covering the same site, summed mode."""
        covering = [
            # Group 1: NCSHK
            _CoveringPeptide(bare_sequence="NCSHK", mod_name="Unmodified", intensities=[100.0]),
            _CoveringPeptide(bare_sequence="NCSHK", mod_name="HexNAc", intensities=[300.0]),
            # Group 2: RNCSHKL
            _CoveringPeptide(bare_sequence="RNCSHKL", mod_name="Unmodified", intensities=[200.0]),
            _CoveringPeptide(bare_sequence="RNCSHKL", mod_name="HexNAc", intensities=[200.0]),
        ]
        stats = quantify_site(covering, self._mod_names(), num_samples=1, sum_across_samples=True)

        # Group 1: Unmod=100/400=0.25, HexNAc=300/400=0.75
        # Group 2: Unmod=200/400=0.50, HexNAc=200/400=0.50
        # avg Unmod = (0.25+0.50)/2 = 0.375
        assert abs(stats["Unmodified"].avg_proportion - 0.375) < 1e-10
        assert abs(stats["HexNAc"].avg_proportion - 0.625) < 1e-10
        assert stats["Unmodified"].num_measurements == 2

    def test_no_coverage(self):
        """Empty coverage should produce NaN stats."""
        stats = quantify_site([], self._mod_names(), num_samples=3, sum_across_samples=True)
        assert math.isnan(stats["Unmodified"].avg_proportion)
        assert stats["Unmodified"].num_measurements == 0


class TestExtractAccession:
    def test_uniprot_format(self):
        assert _extract_accession(">sp|P12345|PROT_HUMAN desc") == "P12345"

    def test_simple_format(self):
        assert _extract_accession(">MyProtein some description") == "MyProtein"

    def test_trembl_format(self):
        assert _extract_accession(">tr|Q99999|Q99999_HUMAN") == "Q99999"
