import pytest

from voxshield.risk.calibration import CalibrationStatus, UncalibratedRiskCalibrator


def test_uncalibrated_calibrator_preserves_engineering_score() -> None:
    result = UncalibratedRiskCalibrator().calibrate(62.0)
    assert result.score == 62.0
    assert result.status is CalibrationStatus.UNCALIBRATED
    assert "not a probability" in result.note


def test_calibrator_rejects_out_of_range_scores() -> None:
    with pytest.raises(ValueError):
        UncalibratedRiskCalibrator().calibrate(101.0)
