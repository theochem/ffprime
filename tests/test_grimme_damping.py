import pytest
from numpy.testing import assert_allclose

from ffprime.utils.potentials import (
    angstrom,
    compute_d1_grimme_dispersion_interaction,
    compute_d2_grimme_dispersion_interaction,
)


@pytest.mark.parametrize(
    ("func", "r0", "s6"),
    [
        (compute_d1_grimme_dispersion_interaction, 1.61, 1.4),
        (compute_d2_grimme_dispersion_interaction, 1.452, 1.2),
    ],
)
def test_grimme_damping_is_one_half_at_r0(func, r0, s6):
    # C-C pair (blyp) at the sum of the van der Waals radii, which are tabulated in angstrom
    r, c6 = 2 * r0 * angstrom, 46.6
    energy = func([c6], [c6], [[0.0, 0.0, 0.0]], [[0.0, 0.0, r]], [6], [6], method="blyp")
    assert_allclose(energy, -0.5 * s6 * c6 / r**6, rtol=1e-10)
