"""Tests for peptide parsing."""

from pathlib import Path

from glycomsquant.peptide import (
    ModInPeptide,
    build_static_mod_lookup,
    get_mod_state_at_position,
    parse_sage_peptide,
    strip_static_mods,
)
from glycomsquant.config import ModificationDef, QuantConfig


class TestParseSagePeptide:
    def test_no_mods(self):
        bare, mods = parse_sage_peptide("ACDEFGHK")
        assert bare == "ACDEFGHK"
        assert mods == []

    def test_single_mod(self):
        bare, mods = parse_sage_peptide("N[+203.079]CSHK")
        assert bare == "NCSHK"
        assert len(mods) == 1
        assert mods[0] == ModInPeptide(position=1, residue="N", mass=203.079)

    def test_multiple_mods(self):
        bare, mods = parse_sage_peptide("AC[+57.021]N[+2.988]SK")
        assert bare == "ACNSK"
        assert len(mods) == 2
        assert mods[0] == ModInPeptide(position=2, residue="C", mass=57.021)
        assert mods[1] == ModInPeptide(position=3, residue="N", mass=2.988)

    def test_negative_mass(self):
        bare, mods = parse_sage_peptide("M[-17.027]ACSK")
        assert bare == "MACSK"
        assert len(mods) == 1
        assert mods[0].mass == -17.027
        assert mods[0].position == 1

    def test_adjacent_mods(self):
        bare, mods = parse_sage_peptide("N[+203.079]N[+2.988]SK")
        assert bare == "NNSK"
        assert len(mods) == 2
        assert mods[0] == ModInPeptide(position=1, residue="N", mass=203.079)
        assert mods[1] == ModInPeptide(position=2, residue="N", mass=2.988)

    def test_mod_at_end(self):
        bare, mods = parse_sage_peptide("ACSK[+203.079]")
        assert bare == "ACSK"
        assert len(mods) == 1
        assert mods[0] == ModInPeptide(position=4, residue="K", mass=203.079)


class TestStripStaticMods:
    def test_strips_static(self):
        mods = [
            ModInPeptide(position=2, residue="C", mass=57.021),
            ModInPeptide(position=3, residue="N", mass=203.079),
        ]
        static = {"C": {57.021}}
        result = strip_static_mods(mods, static, tolerance=0.01)
        assert len(result) == 1
        assert result[0].residue == "N"

    def test_keeps_non_static(self):
        mods = [ModInPeptide(position=1, residue="N", mass=203.079)]
        static = {"C": {57.021}}
        result = strip_static_mods(mods, static, tolerance=0.01)
        assert len(result) == 1


class TestGetModStateAtPosition:
    def _make_config(self) -> QuantConfig:
        return QuantConfig(
            sage_dirs=(Path("/tmp"),),
            output_dir=Path("/tmp"),
            modifications=(
                ModificationDef(name="Unmodified", mass=None),
                ModificationDef(name="Deamidation", mass=2.988),
                ModificationDef(name="HexNAc", mass=203.079),
            ),
            mass_tolerance=0.01,
            q_value_threshold=0.01,
            site_filter_regex=None,
            sum_intensities_across_samples=True,
            comparison=None,
        )

    def test_matching_mod(self):
        config = self._make_config()
        mods = [ModInPeptide(position=3, residue="N", mass=203.079)]
        result = get_mod_state_at_position(mods, 3, config)
        assert result.name == "HexNAc"

    def test_unmodified_position(self):
        config = self._make_config()
        mods = [ModInPeptide(position=3, residue="N", mass=203.079)]
        result = get_mod_state_at_position(mods, 1, config)
        assert result.name == "Unmodified"

    def test_mass_within_tolerance(self):
        config = self._make_config()
        mods = [ModInPeptide(position=1, residue="N", mass=2.985)]
        result = get_mod_state_at_position(mods, 1, config)
        assert result.name == "Deamidation"
