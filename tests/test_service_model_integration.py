"""Model Lead acceptance check for the integrated Stage 3 service."""
from mp299.service_smoke import smoke_test
from mp299.champion import selected_metadata


def test_service_prediction_matches_selected_champion_and_model_file():
    result = smoke_test()
    assert result["prediction_status"] == 200
    assert result["predictions_match"]
    assert result["champion_version"] == selected_metadata()["version"]
