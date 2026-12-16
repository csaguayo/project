
"""Integration and smoke tests for the Frutecho project."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache"


def test_project_runs():
    if not (CACHE_DIR / "weather").exists():
        pytest.skip("Run the pipeline to populate the weather cache.")

    result = subprocess.run(
        [sys.executable, "code/project.py"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=ROOT,
    )

    assert result.returncode == 0, result.stderr
    assert "FRUTECHO PIPELINE COMPLETED SUCCESSFULLY!" in result.stdout
    assert "525,600" in result.stdout


def test_generated_datasets():
    expected = {
        "raw_weather.csv": 525600,
        "processed_weather.csv": 525600,
        "location_summary.csv": 60,
        "country_summary.csv": 20,
        "monthly_summary.csv": 720,
        "extreme_cooling_events.csv": 20,
        "country_markets.csv": 20,
        "location_markets.csv": 60,
    }

    if not (CACHE_DIR / "processed_weather.csv").exists():
        pytest.skip("Run the pipeline before testing generated datasets.")

    for filename, expected_rows in expected.items():
        path = CACHE_DIR / filename

        assert path.exists(), f"Missing output: {filename}"

        dataset = pd.read_csv(path)

        assert len(dataset) == expected_rows


def test_dashboard_loads():
    if not (CACHE_DIR / "country_markets.csv").exists():
        pytest.skip("Run the pipeline before testing the dashboard.")

    app = AppTest.from_file(
        str(ROOT / "code" / "dashboard.py"),
        default_timeout=60,
    ).run()

    assert len(app.exception) == 0, str(app.exception)
    assert len(app.tabs) == 4
