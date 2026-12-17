import pytest

from researchlens.eval_day6_cranfield import rank_configurations


def test_rank_configurations_detects_ties_for_ii_and_pii():
    summaries = {
        "E1": {"map_at_100": 0.284756},
        "E2": {"map_at_100": 0.301599},
        "E3": {"map_at_100": 0.282951},
        "E4": {"map_at_100": 0.301231},
        "E5": {"map_at_100": 0.284756},
        "E6": {"map_at_100": 0.301599},
        "E7": {"map_at_100": 0.282951},
        "E8": {"map_at_100": 0.301231},
    }
    res = rank_configurations(summaries, metric="map_at_100")
    assert res["best_configurations"] == ["E2", "E6"]
    assert res["worst_configurations"] == ["E3", "E7"]
    assert res["best_value"] == pytest.approx(0.301599)
    assert res["worst_value"] == pytest.approx(0.282951)
