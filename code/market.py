
"""
Preliminary market opportunity analysis for Frutecho.

Ranks sampled agricultural markets using environmental
heat exposure and hypothetical evaporative cooling
suitability.

These indicators are not revenue forecasts or validated
predictions of Frutecho hardware performance.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache"


def calculate_opportunity(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate climate-based market opportunity."""

    df = summary.copy()

    df["heat_need_score"] = df["pct_above_80"]

    df["technology_suitability_score"] = (
        df["pct_target_80"]
    )

    # Percentage of all sampled hours that are both
    # above 80 F and compatible with the 70 F target.

    df["climate_opportunity_score"] = (
        df["target_80_hours"]
        / df["observations"]
        * 100
    )

    # Average annual compatible hot hours per location.

    df["equivalent_opportunity_hours"] = (
        df["climate_opportunity_score"]
        / 100
        * 8760
    )

    df["market_rank"] = (
        df["climate_opportunity_score"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    return df.sort_values(
        "market_rank"
    ).reset_index(drop=True)


def classify_markets(
    summary: pd.DataFrame,
    heat_threshold: float = 25,
    suitability_threshold: float = 50,
) -> pd.DataFrame:
    """Classify markets by need and suitability."""

    df = summary.copy()

    high_need = (
        df["heat_need_score"] >= heat_threshold
    )

    high_suitability = (
        df["technology_suitability_score"]
        >= suitability_threshold
    )

    df["market_category"] = (
        "Lower need / Lower suitability"
    )

    df.loc[
        high_need & high_suitability,
        "market_category",
    ] = "High need / High suitability"

    df.loc[
        high_need & ~high_suitability,
        "market_category",
    ] = "High need / Lower suitability"

    df.loc[
        ~high_need & high_suitability,
        "market_category",
    ] = "Lower need / High suitability"

    df.loc[
        df["technology_suitability_score"].isna(),
        "market_category",
    ] = "Insufficient hot-hour observations"

    return df


def build_market_intelligence(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    """Execute the market intelligence pipeline."""

    markets = calculate_opportunity(summary)

    markets = classify_markets(markets)

    return markets


if __name__ == "__main__":

    print("FRUTECHO MARKET INTELLIGENCE")

    countries = pd.read_csv(
        CACHE_DIR / "country_summary.csv"
    )

    locations = pd.read_csv(
        CACHE_DIR / "location_summary.csv"
    )

    country_markets = build_market_intelligence(
        countries
    )

    location_markets = build_market_intelligence(
        locations
    )

    country_markets.to_csv(
        CACHE_DIR / "country_markets.csv",
        index=False,
    )

    location_markets.to_csv(
        CACHE_DIR / "location_markets.csv",
        index=False,
    )

    columns = [
        "market_rank",
        "country",
        "heat_need_score",
        "technology_suitability_score",
        "climate_opportunity_score",
        "equivalent_opportunity_hours",
    ]

    print("\nGLOBAL COUNTRY MARKET RANKINGS")

    print(
        country_markets[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nTOP 15 AGRICULTURAL LOCATIONS")

    location_columns = [
        "market_rank",
        "country",
        "location",
        "heat_need_score",
        "technology_suitability_score",
        "climate_opportunity_score",
    ]

    print(
        location_markets[location_columns]
        .head(15)
        .round(2)
        .to_string(index=False)
    )

    print("\nMARKET CLASSIFICATIONS")

    print(
        country_markets["market_category"]
        .value_counts()
    )

    print("\nMARKET INTELLIGENCE SUCCESSFUL!")
