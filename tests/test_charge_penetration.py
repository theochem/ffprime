import numpy as np
from numpy.testing import assert_allclose

from ffprime.utils.potentials import (
    compute_electrostatic_energy_with_cp,
    compute_energy_coulomb_interaction,
)

# water and carbon monoxide, coordinates in bohr
QA, ZA = [-0.8, 0.4, 0.4], [8, 1, 1]
CA = np.array([[0.0, 0.0, 0.0], [1.43, 1.1, 0.0], [-1.43, 1.1, 0.0]])
QB, ZB = [0.2, -0.2], [6, 8]
CB = np.array([[0.0, 0.0, 0.0], [0.3, -2.13, 0.2]])


def test_cp_energy_is_coulomb_energy_at_long_range():
    cb = CB - [0.0, 40.0, 0.0]
    energy = compute_electrostatic_energy_with_cp(QA, QB, ZA, ZB, CA, cb)
    assert_allclose(energy, compute_energy_coulomb_interaction(QA, QB, CA, cb), atol=1e-10)


def test_cp_energy_is_a_sum_over_atom_pairs():
    cb = CB - [0.0, 3.0, 0.0]
    energy = compute_electrostatic_energy_with_cp(QA, QB, ZA, ZB, CA, cb)
    pairs = [
        compute_electrostatic_energy_with_cp(
            QA[i : i + 1], QB[j : j + 1], ZA[i : i + 1], ZB[j : j + 1], CA[i : i + 1], cb[j : j + 1]
        )
        for i in range(3)
        for j in range(2)
    ]
    assert_allclose(energy, sum(pairs), rtol=1e-10)


def test_cp_energy_of_a_pair():
    # C-O pair at 2 angstrom, damping parameters in 1/angstrom
    bohr = 0.529177210903
    r, qa, qb, beta = 2.0, 0.2, -0.3, 0.915
    alpha_c, alpha_o = 2.9137, 3.5677
    ne_c, ne_o = 6 - qa, 8 - qb
    expected = (
        6 * 8
        - 6 * ne_o * (1 - np.exp(-alpha_o * r))
        - 8 * ne_c * (1 - np.exp(-alpha_c * r))
        + ne_c * ne_o * (1 - np.exp(-beta * alpha_c * r)) * (1 - np.exp(-beta * alpha_o * r))
    ) / (r / bohr)
    energy = compute_electrostatic_energy_with_cp(
        [qa], [qb], [6], [8], [[0.0, 0.0, 0.0]], [[0.0, 0.0, r / bohr]]
    )
    assert_allclose(energy, expected, rtol=1e-7)
