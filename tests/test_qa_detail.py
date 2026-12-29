"""QA metric-versus-threshold wording and old-manifest fallbacks."""

from __future__ import annotations

from melos.qa_detail import findings_from_attempt, format_qa_findings


def test_format_failed_metrics_against_applied_thresholds() -> None:
    findings = format_qa_findings(
        checks={
            "lyrics": {"status": "fail", "coverage": 0.52, "min_coverage": 0.70},
            "loudness": {
                "status": "fail",
                "integrated_lufs": -18.4,
                "target_lufs": -16.0,
                "tolerance_lufs": 1.5,
            },
            "piercing_register": {
                "status": "fail",
                "above_share": 0.18,
                "max_above_380": 0.10,
                "median_f0_hz": 412.0,
            },
            "vocal_naturalness": {
                "status": "fail",
                "mismatch_share": 0.35,
                "max_mismatch_share": 0.20,
            },
            "trailing_silence": {
                "status": "fail",
                "trailing_silence_s": 4.2,
                "max_trailing_silence_s": 3.0,
            },
        },
        failure_codes=["LYRIC_RECALL_LOW"],
    )
    assert "lyric recall 0.52 (fail below 0.70)" in findings
    assert "loudness -18.4 LUFS (fail outside -16.0 +/- 1.5)" in findings
    assert "register share above 380 Hz 0.18 (fail above 0.10), median F0 412 Hz" in findings
    assert "formant mismatch share 0.35 (fail above 0.20)" in findings
    assert "trailing silence 4.20s (fail above 3.00s)" in findings


def test_old_attempt_without_findings_uses_checks() -> None:
    findings = findings_from_attempt(
        {
            "attempt": 1,
            "status": "fail",
            "failure_codes": ["LYRIC_RECALL_LOW"],
            "checks": {"lyrics": {"status": "fail", "coverage": 0.41, "min_coverage": 0.70}},
        }
    )
    assert findings == ["lyric recall 0.41 (fail below 0.70)"]


def test_old_attempt_with_only_failure_codes() -> None:
    findings = findings_from_attempt(
        {"attempt": 1, "status": "fail", "failure_codes": ["RENDER_FAILED"]}
    )
    assert findings == ["RENDER_FAILED"]
