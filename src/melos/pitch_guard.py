"""DSP pitch-shift guardrail.

Large DSP pitch shifts (Praat PSOLA, phase vocoder, rubberband formant-frozen
modes) that move pitch by more than about two semitones while leaving the
formants in place produce formant-mismatch "elf" artifacts. Melos therefore
refuses DSP pitch shifts larger than +/-2.0 semitones by default. The safe fix
for a register problem is a native re-render or cover anchored to a
low-register reference, not a bigger DSP shift.

Bypass only with an explicit unsafe flag (`allow_unsafe=True`, CLI
`--allow-unsafe-pitch-shift`), and even then the result must pass the
vocal naturalness gate before it ships.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_MAX_DSP_PITCH_SHIFT_SEMITONES = 2.0

GUARDRAIL_MESSAGE = (
    "DSP pitch shift of {semitones:+.2f} semitones exceeds the +/-{limit:.1f} semitone guardrail. "
    "Large DSP pitch shifts keep the original formants and cause formant-mismatch ('elf') "
    "vocal artifacts. Re-render or run a cover with a low-register reference anchor instead "
    "(melos produce job.json), or pass the explicit unsafe override if you accept the risk "
    "and will re-run the vocal naturalness QA gate."
)


class PitchShiftGuardrailError(ValueError):
    """Raised when a DSP pitch shift exceeds the configured semitone guardrail."""

    code = "DSP_PITCH_SHIFT_BLOCKED"


def max_allowed_semitones(qa_config: dict[str, Any] | None = None) -> float:
    """Read qa.max_dsp_pitch_shift_semitones (default 2.0)."""
    if qa_config and qa_config.get("max_dsp_pitch_shift_semitones") is not None:
        return abs(float(qa_config["max_dsp_pitch_shift_semitones"]))
    return DEFAULT_MAX_DSP_PITCH_SHIFT_SEMITONES


def check_dsp_pitch_shift(
    semitones: float,
    *,
    allow_unsafe: bool = False,
    max_abs_semitones: float | None = None,
    qa_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a guardrail verdict for a requested DSP pitch shift."""
    limit = abs(float(max_abs_semitones)) if max_abs_semitones is not None else max_allowed_semitones(qa_config)
    st = float(semitones)
    blocked = abs(st) > limit + 1e-9
    if blocked and not allow_unsafe:
        return {
            "allowed": False,
            "semitones": st,
            "limit_semitones": limit,
            "unsafe_override": False,
            "code": PitchShiftGuardrailError.code,
            "reason": GUARDRAIL_MESSAGE.format(semitones=st, limit=limit),
            "recommended_action": "rerender_native_with_low_register_anchor",
        }
    return {
        "allowed": True,
        "semitones": st,
        "limit_semitones": limit,
        "unsafe_override": bool(blocked and allow_unsafe),
        "code": None,
        "reason": "within guardrail" if not blocked else "unsafe override accepted; verify vocal naturalness",
        "recommended_action": None,
    }


def assert_dsp_pitch_shift_allowed(
    semitones: float,
    *,
    allow_unsafe: bool = False,
    max_abs_semitones: float | None = None,
    qa_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Raise PitchShiftGuardrailError if the shift is too large and not explicitly overridden."""
    verdict = check_dsp_pitch_shift(
        semitones,
        allow_unsafe=allow_unsafe,
        max_abs_semitones=max_abs_semitones,
        qa_config=qa_config,
    )
    if not verdict["allowed"]:
        raise PitchShiftGuardrailError(verdict["reason"])
    return verdict


def dsp_pitch_shift(
    samples: np.ndarray,
    sr: int,
    semitones: float,
    *,
    allow_unsafe: bool = False,
    max_abs_semitones: float | None = None,
    qa_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Guarded, duration-preserving resampling pitch shift for small corrections.

    The guardrail is checked before any processing. The shift itself resamples
    (which moves formants together with pitch) and then restores duration by
    linear interpolation, so it is intended only for corrections within
    +/-2 semitones.
    """
    verdict = assert_dsp_pitch_shift_allowed(
        semitones,
        allow_unsafe=allow_unsafe,
        max_abs_semitones=max_abs_semitones,
        qa_config=qa_config,
    )
    x = np.asarray(samples, dtype=np.float32)
    ratio = 2.0 ** (float(semitones) / 12.0)
    n = len(x)
    if n < 2 or abs(float(semitones)) < 1e-9:
        return x.copy(), verdict

    def _shift_1d(sig: np.ndarray) -> np.ndarray:
        # Pitch change by reading the signal at 'ratio' speed.
        m = max(2, int(round(n / ratio)))
        pitched = np.interp(np.linspace(0.0, n - 1, m), np.arange(n), sig)
        restored = np.interp(np.linspace(0.0, m - 1, n), np.arange(m), pitched)
        return restored.astype(np.float32)

    if x.ndim == 1:
        out = _shift_1d(x)
    else:
        out = np.stack([_shift_1d(x[:, c]) for c in range(x.shape[1])], axis=1)
    _ = sr
    return np.clip(out, -1.0, 1.0), verdict
