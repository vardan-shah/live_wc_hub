"""
Tests for the prediction log module.

Validates idempotent logging, advance-flag computation, atomic writes,
and corruption handling.
"""

import json
import os
import pytest
import prediction_log


@pytest.fixture(autouse=True)
def isolated_log(tmp_path, monkeypatch):
    """Run every test against a fresh, isolated log file."""
    log_file = tmp_path / "test_predictions.json"
    monkeypatch.setattr(prediction_log, "LOG_PATH", str(log_file))
    return log_file


def _make_match(team1="France", team2="Spain", stage="SEMI_FINALS",
                date="2026-07-14"):
    return {
        "stage": stage, "date": date, "time": "20:00",
        "team1": team1, "team2": team2,
        "score1": None, "score2": None,
        "et1": None, "et2": None,
        "pen1": None, "pen2": None,
        "status": "SCHEDULED", "source": "test",
    }


def _make_prediction(favourite="France"):
    return {
        "team1_win": 0.5, "draw": 0.25, "team2_win": 0.25,
        "favourite": favourite, "confidence": "Moderate",
    }


# ── Idempotent logging ───────────────────────────────────────────────────────

class TestIdempotentLogging:
    def test_first_log_returns_true(self):
        m = _make_match()
        assert prediction_log.log_prediction_if_new(m, _make_prediction()) is True

    def test_second_log_returns_false(self):
        m = _make_match()
        prediction_log.log_prediction_if_new(m, _make_prediction())
        assert prediction_log.log_prediction_if_new(m, _make_prediction()) is False

    def test_second_log_preserves_original_values(self):
        m = _make_match()
        pred1 = {"team1_win": 0.6, "draw": 0.2, "team2_win": 0.2,
                 "favourite": "France", "confidence": "High"}
        pred2 = {"team1_win": 0.3, "draw": 0.25, "team2_win": 0.45,
                 "favourite": "Spain", "confidence": "Closely contested"}

        prediction_log.log_prediction_if_new(m, pred1)
        prediction_log.log_prediction_if_new(m, pred2)  # should be ignored

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["team1_win_prob"] == 0.6, "Original prediction was overwritten"
        assert entry["favourite"] == "France", "Original favourite was overwritten"

    def test_tbd_teams_not_logged(self):
        m = _make_match(team1="TBD", team2="Spain")
        assert prediction_log.log_prediction_if_new(m, _make_prediction()) is False


# ── Advance flag ──────────────────────────────────────────────────────────────

class TestAdvanceFlag:
    def test_advance_flag_true_when_logged_before_match(self, monkeypatch):
        from datetime import datetime, timezone
        # Match is on 2026-07-14, log on 2026-07-13
        fake_now = datetime(2026, 7, 13, 12, 0, 0, tzinfo=timezone.utc)
        monkeypatch.setattr(prediction_log, "datetime",
                            type("MockDT", (), {
                                "now": staticmethod(lambda tz: fake_now),
                            }))
        m = _make_match(date="2026-07-14")
        prediction_log.log_prediction_if_new(m, _make_prediction())

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["logged_in_advance"] is True

    def test_advance_flag_false_when_logged_same_day(self, monkeypatch):
        from datetime import datetime, timezone
        fake_now = datetime(2026, 7, 14, 12, 0, 0, tzinfo=timezone.utc)
        monkeypatch.setattr(prediction_log, "datetime",
                            type("MockDT", (), {
                                "now": staticmethod(lambda tz: fake_now),
                            }))
        m = _make_match(date="2026-07-14")
        prediction_log.log_prediction_if_new(m, _make_prediction())

        log = prediction_log._load_log()
        entry = list(log.values())[0]
        assert entry["logged_in_advance"] is False


# ── Atomic writes and corruption handling ─────────────────────────────────────

class TestAtomicWrites:
    def test_save_creates_valid_json(self, isolated_log):
        m = _make_match()
        prediction_log.log_prediction_if_new(m, _make_prediction())

        # Verify the file is valid JSON
        with open(str(isolated_log), "r") as f:
            data = json.load(f)
        assert len(data) == 1

    def test_no_temp_file_left_after_save(self, isolated_log):
        m = _make_match()
        prediction_log.log_prediction_if_new(m, _make_prediction())

        parent_dir = os.path.dirname(str(isolated_log))
        tmp_files = [f for f in os.listdir(parent_dir) if f.endswith(".tmp")]
        assert len(tmp_files) == 0, f"Temp file(s) left behind: {tmp_files}"

    def test_corrupt_json_raises_instead_of_silent_empty(self, isolated_log):
        """A corrupt log file should raise, not silently return empty."""
        with open(str(isolated_log), "w") as f:
            f.write("{broken json...}")

        with pytest.raises(json.JSONDecodeError):
            prediction_log._load_log()


# ── Track record ──────────────────────────────────────────────────────────────

class TestTrackRecord:
    def test_empty_log_returns_zero_stats(self):
        record = prediction_log.get_track_record()
        assert record["total_logged"] == 0
        assert record["resolved"] == 0
        assert record["accuracy"] is None

    def test_resolved_matches_counted(self):
        m = _make_match(date="2026-07-10")
        prediction_log.log_prediction_if_new(m, _make_prediction(favourite="France"))

        finished = _make_match(date="2026-07-10")
        finished["score1"] = 2
        finished["score2"] = 0
        finished["status"] = "FINISHED"
        prediction_log.update_results([finished])

        record = prediction_log.get_track_record()
        assert record["resolved"] == 1
        assert record["correct"] == 1
        assert record["accuracy"] == 1.0
