import pytest

from mdps.config import DISEASES, risk_band
from mdps.data import load_dataset
from mdps.inference import validate


@pytest.mark.parametrize("key", list(DISEASES))
def test_defaults_are_valid_inputs(key):
    disease = DISEASES[key]
    assert validate(key, {f.name: f.default for f in disease.features}) == []


@pytest.mark.parametrize("key", list(DISEASES))
def test_form_bounds_cover_the_dataset(key):
    """Every real value in the data must be enterable in the form."""
    disease = DISEASES[key]
    X, _, _ = load_dataset(key)
    for f in disease.features:
        col = X[f.name]
        if f.is_choice:
            # Only the documented missing-value codes may fall outside the options.
            extra = set(col.unique()) - set(f.options)
            assert extra <= {4.0, 0.0}, (f.name, extra)
        else:
            lo = 0 if f.zero_is_missing else f.min
            assert col.min() >= lo and col.max() <= f.max, f.name


@pytest.mark.parametrize(
    "p, band", [(0.0, "Low"), (0.249, "Low"), (0.25, "Moderate"), (0.5, "Elevated"), (0.75, "High"), (1.0, "High")]
)
def test_risk_bands(p, band):
    assert risk_band(p)[0] == band
