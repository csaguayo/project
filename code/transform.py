
"""
Data transformation pipeline for Frutecho.

Combines historical atmospheric observations with
geographic metadata and calculates environmental
heat exposure and evaporative cooling indicators.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"

UPPER_TARGET = 70
LOWER_TARGET = 60
HIGH_HEAT_THRESHOLD = 80


def load_raw_weather() -> pd.DataFrame:
    """Load extracted historical weather data."""

    weather = pd.read_csv(
        CACHE_DIR / "raw_weather.csv"
    )

    weather["time"] = pd.to_datetime(
        weather["time"], utc=True
    )

    return weather


def merge_locations(
    weather: pd.DataFrame,
    locations: pd.DataFrame,
) -> pd.DataFrame:
    """Join weather observations with location metadata."""

    merged = weather.merge(
        locations,
        on="location_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError(
            "Some weather records have no matching location"
        )

    merged = merged.drop(columns="_merge")

    if len(merged) != len(weather):
        raise ValueError(
            "Merge unexpectedly changed the number of rows"
        )

    return merged


def clean_weather(
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and clean atmospheric observations."""

    df = weather.copy()

    numeric_columns = [
        "temperature_2m",
        "relative_humidity_2m",
        "wet_bulb_temperature_2m",
        "vapour_pressure_deficit",
        "wind_speed_10m",
        "surface_pressure",
        "shortwave_radiation",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    if df[numeric_columns].isna().any().any():
        raise ValueError("Missing or invalid weather values")

    if df.duplicated(
        subset=["location_id", "time"]
    ).any():
        raise ValueError("Duplicate weather observations")

    if not df["relative_humidity_2m"].between(
        0, 100
    ).all():
        raise ValueError("Invalid relative humidity")

    nonnegative_columns = [
        "vapour_pressure_deficit",
        "wind_speed_10m",
        "shortwave_radiation",
    ]

    for column in nonnegative_columns:
        if df[column].lt(0).any():
            raise ValueError(
                f"Negative values detected in {column}"
            )

    if df["surface_pressure"].le(0).any():
        raise ValueError("Invalid atmospheric pressure")

    return df


def add_local_time(
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Convert UTC timestamps to each location's local time."""

    datasets = []

    for timezone, group in weather.groupby(
        "timezone", sort=False
    ):

        group = group.copy()

        local = group["time"].dt.tz_convert(timezone)

        group["local_time"] = local.dt.strftime(
            "%Y-%m-%d %H:%M:%S%z"
        )

        group["year"] = local.dt.year
        group["month"] = local.dt.month
        group["month_name"] = local.dt.month_name()
        group["hour"] = local.dt.hour

        group["is_daytime"] = (
            group["hour"].between(6, 17)
        )

        datasets.append(group)

    return pd.concat(
        datasets, ignore_index=True
    )


def add_cooling_features(
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate heat and evaporative cooling indicators."""

    df = weather.copy()

    ambient = df["temperature_2m"]
    wet_bulb = df["wet_bulb_temperature_2m"]

    depression = ambient - wet_bulb

    # Allow a small tolerance for rounded API measurements.
    if depression.lt(-0.2).any():
        raise ValueError(
            "Wet-bulb temperature exceeds ambient temperature"
        )

    df["wet_bulb_depression"] = (
        depression.clip(lower=0).round(2)
    )

    for threshold in [70, 80, 90, 100]:
        df[f"heat_above_{threshold}"] = (
            ambient > threshold
        )

    df["target_70_possible"] = (
        wet_bulb <= UPPER_TARGET
    )

    df["target_60_possible"] = (
        wet_bulb <= LOWER_TARGET
    )

    # Hypothetical direct evaporative cooling scenarios.
    # These are not measured Frutecho performance values.

    for effectiveness in [40, 60, 80]:

        df[f"cooling_{effectiveness}"] = (
            ambient
            - (effectiveness / 100)
            * df["wet_bulb_depression"]
        ).round(2)

    df["favorable_hot_hour"] = (
        (ambient > HIGH_HEAT_THRESHOLD)
        & df["target_70_possible"]
    )

    return df


def transform_weather(
    weather: pd.DataFrame,
    locations: pd.DataFrame,
) -> pd.DataFrame:
    """Execute the complete transformation pipeline."""

    weather = merge_locations(weather, locations)

    weather = clean_weather(weather)

    weather = add_local_time(weather)

    weather = add_cooling_features(weather)

    weather = weather.sort_values(
        ["location_id", "time"]
    ).reset_index(drop=True)

    return weather


if __name__ == "__main__":

    print("FRUTECHO DATA TRANSFORMATION")

    weather = load_raw_weather()

    locations = pd.read_csv(
        DATA_DIR / "locations.csv"
    )

    print(f"Raw observations: {len(weather):,}")
    print(f"Locations: {len(locations)}")

    processed = transform_weather(
        weather, locations
    )

    print("\nTRANSFORMATION SUMMARY")

    print(f"Processed records: {len(processed):,}")
    print(f"Columns: {len(processed.columns)}")
    print(f"Countries: {processed['country'].nunique()}")
    print(f"Missing values: {processed.isna().sum().sum()}")

    print("\nWet-bulb depression statistics:")

    print(
        processed["wet_bulb_depression"].describe()
    )

    print("\nSample cooling calculations:")

    columns = [
        "location",
        "temperature_2m",
        "relative_humidity_2m",
        "wet_bulb_temperature_2m",
        "wet_bulb_depression",
        "cooling_40",
        "cooling_60",
        "cooling_80",
    ]

    print(
        processed[columns].head().to_string(index=False)
    )

    output_path = CACHE_DIR / "processed_weather.csv"

    processed.to_csv(output_path, index=False)

    print(f"\nSaved to: {output_path}")

    print("\nDATA TRANSFORMATION SUCCESSFUL!")
