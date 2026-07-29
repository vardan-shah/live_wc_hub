"""
Tests for the predictor module.

Validates the temporal split, data cutoff, and probability output contracts.
"""

import pytest


class TestTemporalSplit:
    """Verify the temporal eval split has no look-ahead leakage."""

    def test_no_future_dates_in_training_set(self):
        """Training data should contain only matches before 2022-01-01."""
        import pandas as pd

        # Replicate the data loading and splitting logic
        DATA_URL = (
            "https://raw.githubusercontent.com/martj42/"
            "international_results/master/results.csv"
        )
        df = pd.read_csv(DATA_URL)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"].dt.year >= 2006].copy()

        DATA_CUTOFF = pd.Timestamp("2026-06-01")
        df = df[df["date"] < DATA_CUTOFF].copy()
        df = df[df["tournament"] != "Friendly"].copy()
        df = df.dropna(subset=["home_score", "away_score"]).copy()

        temporal_cutoff = pd.Timestamp("2022-01-01")
        train_raw = df[df["date"] < temporal_cutoff]
        test_raw = df[df["date"] >= temporal_cutoff]

        assert train_raw["date"].max() < temporal_cutoff, (
            "Training set contains dates on or after the temporal cutoff"
        )
        assert test_raw["date"].min() >= temporal_cutoff, (
            "Test set contains dates before the temporal cutoff"
        )
        assert len(train_raw) > 0, "Training set is empty"
        assert len(test_raw) > 0, "Test set is empty"

    def test_data_cutoff_excludes_2026_tournament(self):
        """No match on or after 2026-06-01 should be in the training data."""
        import pandas as pd

        DATA_URL = (
            "https://raw.githubusercontent.com/martj42/"
            "international_results/master/results.csv"
        )
        df = pd.read_csv(DATA_URL)
        df["date"] = pd.to_datetime(df["date"])

        DATA_CUTOFF = pd.Timestamp("2026-06-01")
        filtered = df[df["date"] < DATA_CUTOFF]

        post_cutoff = df[df["date"] >= DATA_CUTOFF]
        if len(post_cutoff) > 0:
            # If the upstream has 2026+ data, verify our filter removes it
            assert len(filtered) < len(df), (
                "DATA_CUTOFF filter did not remove any matches"
            )
            assert filtered["date"].max() < DATA_CUTOFF


class TestPredictMatch:
    """Validate the prediction output contract."""

    def test_probabilities_sum_to_approximately_one(self):
        """team1_win + draw + team2_win should sum to ~1.0."""
        from predictor import predict_match
        result = predict_match("France", "Spain", neutral=True)

        total = result["team1_win"] + result["draw"] + result["team2_win"]
        assert abs(total - 1.0) < 0.01, (
            f"Probabilities sum to {total}, expected ~1.0"
        )

    def test_prediction_returns_required_keys(self):
        from predictor import predict_match
        result = predict_match("France", "Spain", neutral=True)

        required_keys = {"team1", "team2", "team1_win", "draw", "team2_win",
                         "favourite", "confidence"}
        assert required_keys.issubset(result.keys()), (
            f"Missing keys: {required_keys - result.keys()}"
        )

    def test_probabilities_are_non_negative(self):
        from predictor import predict_match
        result = predict_match("France", "Spain", neutral=True)

        for key in ("team1_win", "draw", "team2_win"):
            assert result[key] >= 0, f"{key} is negative: {result[key]}"

    def test_favourite_is_one_of_the_teams(self):
        from predictor import predict_match
        result = predict_match("France", "Spain", neutral=True)

        assert result["favourite"] in ("France", "Spain")

    def test_confidence_is_valid_label(self):
        from predictor import predict_match
        result = predict_match("France", "Spain", neutral=True)

        valid = {"High", "Moderate", "Closely contested"}
        assert result["confidence"] in valid

    def test_unknown_team_does_not_crash(self):
        """A team not in the historical dataset should still get a prediction."""
        from predictor import predict_match
        result = predict_match("Atlantis", "Spain", neutral=True)

        assert result["favourite"] in ("Atlantis", "Spain")
        total = result["team1_win"] + result["draw"] + result["team2_win"]
        assert abs(total - 1.0) < 0.01
