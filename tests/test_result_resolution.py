"""
Tests for result resolution in prediction_log.py.

Validates that update_results correctly determines the match winner
for regulation-time, extra-time (AET), and penalty shootout outcomes.
"""

import json
import os
import tempfile
import pytest

# We need to patch LOG_PATH before importing to avoid touching the real ledger
import prediction_log


@pytest.fixture(autouse=True)
def isolated_log(tmp_path, monkeypatch):
    """Run every test against a fresh, isolated log file."""
    log_file = tmp_path / "test_predictions.json"
    monkeypatch.setattr(prediction_log, "LOG_PATH", str(log_file))
    return log_file


def _make_match(team1, team2, score1, score2, et1=None, et2=None,
                pen1=None, pen2=None, stage="QUARTER_FINALS",
                date="2026-07-10", status="FINISHED"):
    """Helper to create a normalised match dict."""
    return {
        "stage": stage, "date": date, "time": "20:00",
        "team1": team1, "team2": team2,
        "score1": score1, "score2": score2,
        "et1": et1, "et2": et2,
        "pen1": pen1, "pen2": pen2,
        "status": status, "source": "test",
    }


def _seed_prediction(match, favourite="France"):
    """Log a prediction for the given match so update_results can resolve it."""
    prediction_log.log_prediction_if_new(match, {
        "team1_win": 0.5, "draw": 0.25, "team2_win": 0.25,
        "favourite": favourite, "confidence": "Moderate",
    })


# ── Regulation-time outcomes ──────────────────────────────────────────────────

class TestRegulationTimeWinner:
    def test_team1_wins_in_regulation(self):
        m = _make_match("France", "Morocco", 2, 0)
        _seed_prediction(m, favourite="France")
        prediction_log.update_results([m])

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["actual_winner"] == "France"
        assert entry["actual_result"] == "2-0"
        assert entry["correct"] is True

    def test_team2_wins_in_regulation(self):
        m = _make_match("France", "Morocco", 0, 2)
        _seed_prediction(m, favourite="Morocco")
        prediction_log.update_results([m])

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["actual_winner"] == "Morocco"
        assert entry["actual_result"] == "0-2"


# ── Extra-time outcomes ───────────────────────────────────────────────────────

class TestExtraTimeWinner:
    def test_et_winner_when_ft_is_draw(self):
        """A 1-1 FT score with 2-1 ET should record team1 as winner, not Draw."""
        m = _make_match("Norway", "England", 1, 1, et1=1, et2=2)
        _seed_prediction(m, favourite="England")
        prediction_log.update_results([m])

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["actual_winner"] == "England", (
            f"Expected 'England' but got {entry['actual_winner']!r} — "
            "extra-time scores should determine the winner when FT is a draw"
        )
        assert "AET" in entry["actual_result"]

    def test_et_winner_team1(self):
        m = _make_match("Belgium", "Senegal", 2, 2, et1=3, et2=2)
        _seed_prediction(m, favourite="Belgium")
        prediction_log.update_results([m])

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["actual_winner"] == "Belgium"
        assert "AET" in entry["actual_result"]


# ── Penalty outcomes ──────────────────────────────────────────────────────────

class TestPenaltyWinner:
    def test_penalty_winner_when_et_is_also_draw(self):
        """FT 1-1, ET 1-1, penalties 4-3 → team1 wins."""
        m = _make_match("Germany", "Paraguay", 1, 1, et1=1, et2=1, pen1=3, pen2=4)
        _seed_prediction(m, favourite="Paraguay")
        prediction_log.update_results([m])

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["actual_winner"] == "Paraguay"
        assert "pens" in entry["actual_result"]

    def test_penalty_winner_team1(self):
        m = _make_match("Switzerland", "Colombia", 0, 0, et1=0, et2=0, pen1=4, pen2=3)
        _seed_prediction(m, favourite="Switzerland")
        prediction_log.update_results([m])

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["actual_winner"] == "Switzerland"
        assert "pens" in entry["actual_result"]


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_genuine_draw_without_et_or_pen(self):
        """A true draw (no ET, no pens) should be recorded as Draw."""
        m = _make_match("Spain", "Belgium", 1, 1, stage="GROUP_A")
        _seed_prediction(m, favourite="Spain")
        prediction_log.update_results([m])

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["actual_winner"] == "Draw"
        assert entry["actual_result"] == "1-1"

    def test_unfinished_match_not_resolved(self):
        """A SCHEDULED match should not be resolved."""
        m = _make_match("Spain", "Belgium", None, None, status="SCHEDULED")
        _seed_prediction(m, favourite="Spain")
        resolved = prediction_log.update_results([m])
        assert resolved == 0

    def test_already_resolved_not_overwritten(self):
        """If a match is already resolved, update_results should skip it."""
        m = _make_match("France", "Morocco", 2, 0)
        _seed_prediction(m, favourite="France")
        prediction_log.update_results([m])

        # Call again — should not increment
        resolved = prediction_log.update_results([m])
        assert resolved == 0
