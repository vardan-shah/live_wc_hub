"""
Tests for the openfootball fallback parser in live_data.py.

Validates that _fetch_openfootball correctly parses the upstream schema
and that _detect_stage maps all known round names.
"""

from live_data import _detect_stage, _ROUND_MAP, KNOCKOUT_STAGES


# ── _detect_stage mapping ────────────────────────────────────────────────────

class TestDetectStage:
    """Verify that every upstream round name resolves to a KNOCKOUT_STAGES code."""

    UPSTREAM_ROUND_NAMES = [
        ("Round of 32", "ROUND_OF_32"),
        ("Round of 16", "ROUND_OF_16"),
        ("Quarter-final", "QUARTER_FINALS"),
        ("Semi-final", "SEMI_FINALS"),
        ("Match for third place", "THIRD_PLACE"),
        ("Final", "FINAL"),
    ]

    def test_all_upstream_round_names_detected(self):
        for round_name, expected_stage in self.UPSTREAM_ROUND_NAMES:
            result = _detect_stage(round_name)
            assert result == expected_stage, (
                f"_detect_stage({round_name!r}) returned {result!r}, expected {expected_stage!r}"
            )

    def test_group_stage_returns_none(self):
        group_names = ["Matchday 1", "Matchday 8", "Matchday 14", "Group A"]
        for name in group_names:
            assert _detect_stage(name) is None, (
                f"_detect_stage({name!r}) should return None for non-knockout round"
            )

    def test_case_insensitive_matching(self):
        assert _detect_stage("QUARTER-FINAL") == "QUARTER_FINALS"
        assert _detect_stage("semi-final") == "SEMI_FINALS"
        assert _detect_stage("FINAL") == "FINAL"

    def test_all_round_map_values_are_knockout_stages(self):
        """Every mapped stage code should be in KNOCKOUT_STAGES."""
        for key, stage in _ROUND_MAP.items():
            assert stage in KNOCKOUT_STAGES, (
                f"_ROUND_MAP[{key!r}] = {stage!r} is not in KNOCKOUT_STAGES"
            )


# ── Upstream schema contract ─────────────────────────────────────────────────

class TestOpenfootballSchema:
    """
    Contract test: fetch the actual upstream JSON and verify the schema
    assumptions that _fetch_openfootball depends on.

    These tests hit the network — mark with @pytest.mark.network if you
    want to skip them in offline CI.
    """

    def test_upstream_has_matches_key(self):
        """The upstream JSON must have a top-level 'matches' list, not 'rounds'."""
        import urllib.request
        import json

        url = (
            "https://raw.githubusercontent.com/openfootball/"
            "worldcup.json/master/2026/worldcup.json"
        )
        data = json.loads(urllib.request.urlopen(url, timeout=15).read())
        assert "matches" in data, "Upstream JSON missing 'matches' key"
        assert isinstance(data["matches"], list), "'matches' should be a list"
        assert len(data["matches"]) > 0, "Upstream 'matches' list is empty"

    def test_upstream_has_knockout_matches(self):
        """At least some matches should have knockout round names."""
        import urllib.request
        import json

        url = (
            "https://raw.githubusercontent.com/openfootball/"
            "worldcup.json/master/2026/worldcup.json"
        )
        data = json.loads(urllib.request.urlopen(url, timeout=15).read())
        knockout_count = sum(
            1 for m in data["matches"]
            if _detect_stage(m.get("round", "")) is not None
        )
        assert knockout_count > 0, "No knockout matches found in upstream data"

    def test_upstream_score_keys(self):
        """Extra-time uses 'et', penalties use 'p' — not 'pen'."""
        import urllib.request
        import json

        url = (
            "https://raw.githubusercontent.com/openfootball/"
            "worldcup.json/master/2026/worldcup.json"
        )
        data = json.loads(urllib.request.urlopen(url, timeout=15).read())

        for m in data["matches"]:
            score = m.get("score", {})
            assert "pen" not in score, (
                f"Unexpected 'pen' key in score for {m.get('team1')} vs {m.get('team2')}. "
                "Upstream uses 'p' for penalties."
            )
            # If extra time exists, it should be 'et'
            if "et" in score:
                assert isinstance(score["et"], list) and len(score["et"]) == 2
            if "p" in score:
                assert isinstance(score["p"], list) and len(score["p"]) == 2
