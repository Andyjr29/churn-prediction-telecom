from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "dashboards" / "streamlit_app.py"


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_app_runs_without_error(app):
    assert not app.exception
    assert len(app.tabs) == 3
    assert len(app.metric) >= 8


def test_no_internet_forces_consistent_record(app):
    app.selectbox(key="InternetService").select("No").run()
    assert not app.exception


def test_no_phone_service(app):
    app.selectbox(key="PhoneService").select("No").run()
    assert not app.exception
