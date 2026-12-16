
"""
Global agricultural heat exposure and evaporative
cooling suitability analysis for Frutecho.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache"


def load_processed_weather() -> pd.DataFrame:
    """Load the transformed atmospheric dataset."""

    return pd.read_csv(
        CACHE_DIR / "processed_weather.csv"
    )


def summarize_weather(
    weather: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """Aggregate environmental risk and cooling indicators."""

    df = weather.copy()

    df["hot_wbd"] = df["wet_bulb_depression"].where(
        df["heat_above_80"]
    )

    df["hot_vpd"] = df["vapour_pressure_deficit"].where(
        df["heat_above_80"]
    )

    df["hot_humidity"] = df["relative_humidity_2m"].where(
        df["heat_above_80"]
    )

    df["hot_wet_bulb"] = df[
        "wet_bulb_temperature_2m"
    ].where(df["heat_above_80"])

    df["hot_target_impossible"] = (
        df["heat_above_80"]
        & ~df["target_70_possible"]
    )

    for effectiveness in [40, 60, 80]:

        df[f"hot_target_{effectiveness}"] = (
            df["heat_above_80"]
            & (df[f"cooling_{effectiveness}"] <= 70)
        )

    summary = (
        df.groupby(group_columns, as_index=False)
        .agg(
            observations=("temperature_2m", "size"),

            avg_temperature=("temperature_2m", "mean"),
            max_temperature=("temperature_2m", "max"),

            avg_humidity=("relative_humidity_2m", "mean"),

            avg_wet_bulb=(
                "wet_bulb_temperature_2m", "mean"
            ),

            avg_wbd=("wet_bulb_depression", "mean"),
            max_wbd=("wet_bulb_depression", "max"),

            avg_vpd=("vapour_pressure_deficit", "mean"),

            hours_above_70=("heat_above_70", "sum"),
            hours_above_80=("heat_above_80", "sum"),
            hours_above_90=("heat_above_90", "sum"),
            hours_above_100=("heat_above_100", "sum"),

            hot_avg_wbd=("hot_wbd", "mean"),
            hot_avg_vpd=("hot_vpd", "mean"),
            hot_avg_humidity=("hot_humidity", "mean"),
            hot_avg_wet_bulb=("hot_wet_bulb", "mean"),

            ideal_target_70_hours=(
                "target_70_possible", "sum"
            ),

            ideal_target_60_hours=(
                "target_60_possible", "sum"
            ),

            favorable_hot_hours=(
                "favorable_hot_hour", "sum"
            ),

            hot_target_impossible_hours=(
                "hot_target_impossible", "sum"
            ),

            target_40_hours=("hot_target_40", "sum"),
            target_60_hours=("hot_target_60", "sum"),
            target_80_hours=("hot_target_80", "sum"),
        )
    )

    for threshold in [70, 80, 90, 100]:

        summary[f"pct_above_{threshold}"] = (
            summary[f"hours_above_{threshold}"]
            / summary["observations"]
            * 100
        )

    hot_hours = summary["hours_above_80"].where(
        summary["hours_above_80"] > 0
    )

    summary["pct_favorable_hot_hours"] = (
        summary["favorable_hot_hours"]
        / hot_hours
        * 100
    )

    summary["pct_hot_target_impossible"] = (
        summary["hot_target_impossible_hours"]
        / hot_hours
        * 100
    )

    for effectiveness in [40, 60, 80]:

        summary[f"pct_target_{effectiveness}"] = (
            summary[f"target_{effectiveness}_hours"]
            / hot_hours
            * 100
        )

    summary["pct_ideal_target_70"] = (
        summary["ideal_target_70_hours"]
        / summary["observations"]
        * 100
    )

    summary["pct_ideal_target_60"] = (
        summary["ideal_target_60_hours"]
        / summary["observations"]
        * 100
    )

    return summary.round(2)


def location_summary(
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Generate one analytical record per location."""

    return summarize_weather(
        weather,
        [
            "location_id",
            "country",
            "country_code",
            "continent",
            "agricultural_region",
            "location",
            "latitude",
            "longitude",
        ],
    )


def country_summary(
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate observations by country or territory."""

    return summarize_weather(
        weather,
        ["country", "country_code", "continent"],
    )


def monthly_summary(
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze seasonal patterns by location."""

    return summarize_weather(
        weather,
        [
            "location_id",
            "country",
            "location",
            "month",
        ],
    )


def extreme_cooling_events(
    weather: pd.DataFrame,
    n: int = 20,
) -> pd.DataFrame:
    """Identify observations with the largest cooling potential."""

    columns = [
        "country",
        "location",
        "local_time",
        "temperature_2m",
        "relative_humidity_2m",
        "wet_bulb_temperature_2m",
        "wet_bulb_depression",
        "cooling_80",
    ]

    return weather.nlargest(
        n, "wet_bulb_depression"
    )[columns]


def run_analysis(
    weather: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Generate all analytical datasets."""

    return {
        "location_summary": location_summary(weather),
        "country_summary": country_summary(weather),
        "monthly_summary": monthly_summary(weather),
        "extreme_cooling_events": extreme_cooling_events(
            weather
        ),
    }


if __name__ == "__main__":

    print("FRUTECHO GLOBAL MARKET ANALYSIS")

    weather = load_processed_weather()

    results = run_analysis(weather)

    for name, dataset in results.items():

        output_path = CACHE_DIR / f"{name}.csv"

        dataset.to_csv(output_path, index=False)

        print(
            f"\n{name}: "
            f"{len(dataset):,} rows, "
            f"{len(dataset.columns)} columns"
        )

    countries = results["country_summary"]

    print("\nTOP 10 COUNTRIES BY HEAT EXPOSURE")

    print(
        countries.nlargest(10, "pct_above_80")[
            [
                "country",
                "avg_temperature",
                "pct_above_80",
                "pct_above_90",
            ]
        ].to_string(index=False)
    )

    print("\nTOP 10 COUNTRIES BY HOT-HOUR COOLING POTENTIAL")

    print(
        countries.nlargest(10, "hot_avg_wbd")[
            [
                "country",
                "hot_avg_wbd",
                "hot_avg_humidity",
                "pct_favorable_hot_hours",
                "pct_target_80",
            ]
        ].to_string(index=False)
    )

    print("\nTOP 10 COUNTRIES BY 80% SCENARIO SUITABILITY")

    print(
        countries.nlargest(10, "pct_target_80")[
            [
                "country",
                "pct_above_80",
                "pct_target_80",
                "hot_avg_wbd",
            ]
        ].to_string(index=False)
    )

    print("\nMAXIMUM EVAPORATIVE COOLING EVENTS")

    print(
        results["extreme_cooling_events"]
        .head(5)
        .to_string(index=False)
    )

    print("\nGLOBAL ANALYSIS SUCCESSFUL!")
