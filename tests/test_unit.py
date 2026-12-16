
"""Unit tests for the Frutecho analytical pipeline."""

import pandas as pd
import pytest

from extract import load_locations
from transform import add_cooling_features, merge_locations
from analysis import summarize_weather
from market import calculate_opportunity, classify_markets


def sample_weather():
    return pd.DataFrame({
        "country": ["Test", "Test", "Test"],
        "temperature_2m": [100.0, 90.0, 65.0],
        "wet_bulb_temperature_2m": [60.0, 80.0, 55.0],
        "relative_humidity_2m": [20.0, 70.0, 50.0],
        "vapour_pressure_deficit": [4.0, 1.0, 0.5],
    })


def test_locations_count():
    locations = load_locations()

    assert len(locations) == 60
    assert locations["country"].nunique() == 20
    assert locations["continent"].nunique() == 6
    assert locations["location_id"].is_unique


def test_locations_coordinates():
    locations = load_locations()

    assert locations["latitude"].between(-90, 90).all()
    assert locations["longitude"].between(-180, 180).all()
    assert locations.isna().sum().sum() == 0


def test_wet_bulb_depression():
    result = add_cooling_features(sample_weather())

    assert result["wet_bulb_depression"].tolist() == [
        40.0, 10.0, 10.0
    ]


def test_cooling_scenarios():
    result = add_cooling_features(sample_weather())

    assert result.loc[0, "cooling_40"] == pytest.approx(84)
    assert result.loc[0, "cooling_60"] == pytest.approx(76)
    assert result.loc[0, "cooling_80"] == pytest.approx(68)


def test_heat_flags():
    result = add_cooling_features(sample_weather())

    assert result["heat_above_80"].tolist() == [
        True, True, False
    ]


def test_theoretical_target():
    result = add_cooling_features(sample_weather())

    assert result["target_70_possible"].tolist() == [
        True, False, True
    ]


def test_favorable_hot_hours():
    result = add_cooling_features(sample_weather())

    assert result["favorable_hot_hour"].tolist() == [
        True, False, False
    ]


def test_location_merge():
    locations = load_locations().iloc[[0]].copy()

    weather = pd.DataFrame({
        "location_id": [locations.iloc[0]["location_id"]],
        "temperature_2m": [95.0],
    })

    result = merge_locations(weather, locations)

    assert len(result) == 1
    assert result.iloc[0]["country"] == "Puerto Rico"


def test_summary_counts():
    weather = add_cooling_features(sample_weather())
    result = summarize_weather(weather, ["country"])

    assert result.iloc[0]["observations"] == 3
    assert result.iloc[0]["hours_above_80"] == 2
    assert result.iloc[0]["favorable_hot_hours"] == 1


def test_summary_percentages():
    weather = add_cooling_features(sample_weather())
    result = summarize_weather(weather, ["country"])

    assert result.iloc[0]["pct_above_80"] == pytest.approx(
        66.67, abs=0.01
    )

    assert result.iloc[0]["pct_target_80"] == pytest.approx(
        50.0
    )


def test_market_opportunity():
    weather = add_cooling_features(sample_weather())
    summary = summarize_weather(weather, ["country"])
    result = calculate_opportunity(summary)

    assert result.iloc[0]["climate_opportunity_score"] == (
        pytest.approx(33.33, abs=0.01)
    )


def test_market_ranking():
    summary = pd.DataFrame({
        "country": ["A", "B"],
        "observations": [100, 100],
        "pct_above_80": [50.0, 40.0],
        "pct_target_80": [60.0, 25.0],
        "target_80_hours": [30, 10],
    })

    result = calculate_opportunity(summary)

    assert result.iloc[0]["country"] == "A"
    assert result.iloc[0]["market_rank"] == 1
    assert result.iloc[0]["climate_opportunity_score"] == 30


def test_market_classification():
    summary = pd.DataFrame({
        "country": ["A", "B"],
        "observations": [100, 100],
        "pct_above_80": [50.0, 40.0],
        "pct_target_80": [60.0, 25.0],
        "target_80_hours": [30, 10],
    })

    ranked = calculate_opportunity(summary)
    result = classify_markets(ranked)

    assert len(result) == 2
    assert len(result.columns) > len(ranked.columns)
