"""Smoke tests that run the real Streamlit pages headlessly."""

import pytest
from streamlit.testing.v1 import AppTest

TIMEOUT = 60


def _run_page(name):
    # AppTest serialises this function's source, so it must be self-contained.
    import mdps.pages as p

    if name in ("diabetes", "heart", "parkinsons"):
        p.make_prediction_page(name)()
    else:
        getattr(p, f"{name}_page")()


def _app(name):
    return AppTest.from_function(_run_page, args=(name,), default_timeout=TIMEOUT)


def test_entry_point_renders_home():
    at = AppTest.from_file("../multiplediseaseprediction.py", default_timeout=TIMEOUT).run()
    assert not at.exception
    assert at.title[0].value == "Multiple Disease Prediction System"


@pytest.mark.parametrize("name", ["home", "batch", "performance", "about"])
def test_static_pages_render(name):
    at = _app(name).run()
    assert not at.exception


@pytest.mark.parametrize("name", ["diabetes", "heart", "parkinsons"])
def test_prediction_page_high_risk_example(name):
    at = _app(name).run()
    assert not at.exception
    next(b for b in at.button if "high-risk" in b.label).click().run()
    next(b for b in at.button if b.label == "Estimate risk").click().run()
    assert not at.exception
    headings = " ".join(m.value for m in at.markdown)
    assert "High risk" in headings or "Elevated risk" in headings


def test_prediction_page_low_risk_example():
    at = _app("heart").run()
    next(b for b in at.button if "low-risk" in b.label).click().run()
    next(b for b in at.button if b.label == "Estimate risk").click().run()
    assert not at.exception
    assert "Low risk" in " ".join(m.value for m in at.markdown)


def test_parkinsons_paste_row_fills_form():
    row = ("phon_R01_S01_1,119.99200,157.30200,74.99700,0.00784,0.00007,0.00370,0.00554,0.01109,"
           "0.04374,0.42600,0.02182,0.03130,0.02971,0.06545,0.02211,21.03300,1,0.414783,0.815285,"
           "-4.813031,0.266482,2.301442,0.284654")
    at = _app("parkinsons").run()
    at.text_area[0].input(row)
    next(b for b in at.button if b.label == "Fill form").click().run()
    assert not at.exception
    assert at.session_state["in:parkinsons:MDVP:Fo(Hz)"] == pytest.approx(119.992)
    assert at.session_state["in:parkinsons:PPE"] == pytest.approx(0.284654)


def test_batch_sample_mode_scores_rows():
    at = _app("batch").run()
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert at.metric[0].value == "25"
