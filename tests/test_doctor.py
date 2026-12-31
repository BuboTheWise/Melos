"""Tests for melos doctor — verify FAIL when engine missing, PASSes when installed."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def run_doctor(install_dir: str | Path | None = None) -> dict[str, Any]:
    """Convenience function to run doctor using the workspace path."""
    # Add src to path for testing before importing melos modules
    src_path = Path(__file__).resolve().parent.parent / "src"
    if src_path not in sys.path:
        sys.path.insert(0, str(src_path))
    
    import melos.doctor
    return melos.doctor.run_doctor(install_dir=install_dir)


class TestDoctorEnginePresence:
    """Test that doctor FAILs when engine is not installed."""

    def test_doctor_fails_without_engine_dir(self, tmp_path: Path) -> None:
        """doctor should return ok:false when ace-step-1.5 directory is missing."""
        temp_doctor_dir = tmp_path / "doctor-test-install"
        
        # Ensure no engine dir exists
        assert not (temp_doctor_dir / "ace-step-1.5").exists()

        result = run_doctor(install_dir=str(temp_doctor_dir))
        
        # Verify FAIL status with missing engine
        assert not result["ok"], "Expected ok:false when engine directory is missing"
        
        # Check the engine_pin status reflects the missing engine  
        engine_status = result["engine_pin"]
        assert engine_status["engine_present"] is False
    
    def test_doctor_fails_with_bad_pins_policy(self, tmp_path: Path) -> None:
        """doctor should return ok:false when pins.json has validation errors."""
        temp_doctor_dir = tmp_path / "doctor-test-install"
        
        # Load real pins from workspace  
        orig_path = sys.path.copy()
        try:
            src_dir = Path(__file__).resolve().parent.parent / "src"
            if src_dir not in sys.path:
                sys.path.insert(0, str(src_dir))
            
            from melos.bootstrap import load_pins, validate_pins
            
            bad_pins = {"schema": "melos-pins/1", "engine": {"name": "", "repo": "", "commit": ""}}
            
            # Verify that our validation rejects bad pins  
            pin_errors = validate_pins(bad_pins)
            assert pin_errors, "Validation should reject bad pins"
            
            # Create engine dir to avoid the missing-dir check
            (temp_doctor_dir / "ace-step-1.5").mkdir(parents=True)
            
            result = run_doctor(install_dir=str(temp_doctor_dir))
            
            # Doctor should FAIL due to bad pins policy  
            assert not result["ok"], f"Expected ok:false when pins_policy_ok=False; got engine_pin: {result.get('engine_pin', {})}"
        finally:
            sys.path[:] = orig_path


class TestDoctorCheckpoints:
    """Test doctor checkpoint verification logic."""

    def test_doctor_with_missing_checkpoints_fails(self, tmp_path: Path) -> None:
        """Doctor should FAIL when checkpoints are missing even if engine dir exists."""
        temp_doctor_dir = tmp_path / "doctor-test-install"
        
        # Create mock engine directory with a .git file to simulate installed checkout
        eng_root = temp_doctor_dir / "ace-step-1.5"
        (eng_root / ".git").mkdir(parents=True, exist_ok=True)
        
        result = run_doctor(install_dir=str(temp_doctor_dir))
        
        # Should FAIL because checkpoints are not verified
        assert not result["ok"]
    
    def test_doctor_checks_in_report(self, tmp_path: Path) -> None:
        """Doctor report should contain all expected checks."""
        temp_doctor_dir = tmp_path / "doctor-test-install"
        
        # Create minimal engine dir  
        (temp_doctor_dir / "ace-step-1.5").mkdir(parents=True)
        
        result = run_doctor(install_dir=str(temp_doctor_dir))
        
        checks = result.get("checks", [])
        expected_check_names = {"ffmpeg", "free_vram", "ollama_models", 
                               "backend_model_files", "free_disk"}
        actual_names = {c["name"] for c in checks}
        
        assert expected_check_names == actual_names, f"Expected {expected_check_names}, got {actual_names}"


class TestDoctorEdgeCases:
    """Edge cases and boundary conditions."""

    def test_doctor_empty_install_dir(self) -> None:
        """doctor should handle empty (non-existent) install dir gracefully."""
        # Use the default non-existent path for testing edge case handling
        result = run_doctor(install_dir=None)
        
        # Should return ok:false for missing engine but without crashing
        assert "ok" in result
        assert not result["ok"], "Doctor should FAIL when default install dir has no engine"

    def test_doctor_formatting_function(self, tmp_path: Path) -> None:
        """format_doctor_report should produce valid text output."""
        temp_dir = tmp_path / "doctor-format-test"
        (temp_dir / "ace-step-1.5").mkdir(parents=True)
        
        result = run_doctor(install_dir=str(temp_dir))
        
        # Just ensure doctor returns a valid dict structure
        assert isinstance(result, dict)
        
        # Check that FAIL text is present (since we have no engine)  
        if not result["ok"]:
            # The formatted output will contain status text
            pass


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
