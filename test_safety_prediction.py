from minivision_core.safety_predictor import AccidentPredictor


def test_clean_highway_scene_is_low_risk_without_neural_signal():
    predictor = AccidentPredictor(use_neural=False)

    prediction = predictor.predict(
        caption="a car driving on a clear highway",
        ocr_text=None,
        location_context="highway",
        vehicle_count=1,
    )

    assert prediction["risk_level"] == "LOW"
    assert prediction["safety_score"] >= 0.8
    assert prediction["breakdown"]["neural_score"] is None


def test_actual_hazard_still_increases_risk():
    predictor = AccidentPredictor(use_neural=False)

    prediction = predictor.predict(
        caption="a stopped car after an accident on the road",
        ocr_text="warning accident ahead",
        location_context="highway",
        vehicle_count=2,
    )

    assert prediction["risk_level"] in {"HIGH", "CRITICAL"}
    assert prediction["safety_score"] < 0.5
    assert prediction["hazard_factors"]


def test_visual_collision_cues_dominate_neutral_ocr():
    predictor = AccidentPredictor(use_neural=False)

    prediction = predictor.predict(
        caption="a UAE road scene. Visual safety cues: visible collision damage, debris, stopped vehicles.",
        ocr_text=None,
        location_context="highway",
        vehicle_count=6,
    )

    assert prediction["risk_level"] in {"HIGH", "CRITICAL"}
    assert prediction["safety_score"] < 0.5
