import pytest
from atomdb import load

from ffprime.utils.part import ELEM2MULT


@pytest.mark.parametrize("atnum", sorted(ELEM2MULT))
def test_reference_atom_loads(atnum):
    """Each neutral reference atom must exist in the AtomDB gaussian dataset."""
    mult = ELEM2MULT[atnum]
    species = load(elem=atnum, charge=0, mult=mult, dataset="gaussian")
    assert species.nelec == atnum
    assert species.mult == mult
