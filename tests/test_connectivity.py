from pathlib import Path

import pytest

from ffprime.utils.connectivity import parse_orca_connectivities


def test_parse_orca_connectivities_reads_real_water_output():
    """Parse bond and angle rows from the checked-in ORCA water output."""
    output = Path(__file__).parents[1] / "examples" / "water_orca.out"

    bonds, angles = parse_orca_connectivities(output)

    assert [bond[:2] for bond in bonds] == [[1, 0], [2, 0]]
    assert [bond[2] for bond in bonds] == pytest.approx([0.9450, 0.9450])
    assert [angle[:3] for angle in angles] == [[1, 0, 2]]
    assert [angle[3] for angle in angles] == pytest.approx([105.13])


def test_parse_orca_connectivities_uses_final_optimized_table(tmp_path):
    output = tmp_path / "multiple_tables.out"
    output.write_text(
        """Optimized Parameters

        1. B(H 1,O 0) 0.80 0.0 0.0 0.80

        Optimized Parameters
        1. B(H 1,O 0) 0.95 0.0 0.0 0.97
        2. A(H 1,O 0,H 2) 100.0 0.0 0.0 104.5
        ----------------------------------------
        """
    )

    bonds, angles = parse_orca_connectivities(output)

    assert bonds == [[1, 0, 0.97]]
    assert angles == [[1, 0, 2, 104.5]]


def test_parse_orca_connectivities_accepts_lowercase_parameter_types(tmp_path):
    output = tmp_path / "lowercase.out"
    output.write_text(
        "Optimized Parameters\n"
        "1. b(H 1,O 0) 0.94 0.0 0.0 0.95\n"
        "2. a(H 1,O 0,H 2) 104.0 0.0 0.0 105.0\n"
    )

    bonds, angles = parse_orca_connectivities(output)

    assert bonds == [[1, 0, 0.95]]
    assert angles == [[1, 0, 2, 105.0]]


def test_parse_orca_connectivities_returns_none_without_heading(tmp_path):
    output = tmp_path / "no_parameters.out"
    output.write_text("ORCA TERMINATED NORMALLY\n")

    assert parse_orca_connectivities(output) is None


def test_parse_orca_connectivities_returns_none_for_empty_table(tmp_path):
    output = tmp_path / "empty_parameters.out"
    output.write_text("Optimized Parameters\n--------------------\n")

    assert parse_orca_connectivities(output) is None


def test_parse_orca_connectivities_rejects_wrong_atom_count(tmp_path):
    output = tmp_path / "invalid_bond.out"
    output.write_text("Optimized Parameters\n1. B(H 1) 0.95 0.0\n")

    with pytest.raises(ValueError, match="Invalid ORCA optimized parameter row"):
        parse_orca_connectivities(output)


def test_parse_orca_connectivities_rejects_non_finite_final_value(tmp_path):
    output = tmp_path / "non_finite.out"
    output.write_text("Optimized Parameters\n1. B(H 1,O 0) 0.95 0.0 0.0 1e999\n")

    with pytest.raises(ValueError, match="Non-finite ORCA optimized parameter"):
        parse_orca_connectivities(output)
