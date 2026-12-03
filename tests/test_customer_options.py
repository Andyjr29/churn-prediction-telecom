import pytest

pytest.importorskip("pydantic")

from api.schemas import CustomerFeatures  # noqa: E402
from src.customer_options import OPTIONS  # noqa: E402


def test_dashboard_options_match_api_schema():
    props = CustomerFeatures.model_json_schema()["properties"]
    for name, values in OPTIONS.items():
        assert sorted(props[name]["enum"], key=str) == sorted(values, key=str), name
