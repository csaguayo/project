
"""
Historical weather extraction pipeline for Frutecho.

Retrieves hourly atmospheric data from the Open-Meteo
Historical Weather API and caches individual locations.

Source:
https://open-meteo.com/en/docs/historical-weather-api
"""

from pathlib import Path
import time

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
WEATHER_CACHE = CACHE_DIR / "weather"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2025-01-01"
END_DATE = "2025-12-31"

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wet_bulb_temperature_2m",
    "vapour_pressure_deficit",
    "wind_speed_10m",
    "surface_pressure",
    "shortwave_radiation",
]


def load_locations() -> pd.DataFrame:
    """Load the agricultural locations dataset."""
    return pd.read_csv(DATA_DIR / "locations.csv")


def validate_weather(
    weather: pd.DataFrame,
    location_id: str,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> None:
    """Validate weather records before accepting them."""

    required_columns = [
        "location_id",
        "time",
        *WEATHER_VARIABLES,
    ]

    missing_columns = set(required_columns) - set(weather.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    expected_times = pd.date_range(
        start=start_date,
        end=pd.Timestamp(end_date) + pd.Timedelta(hours=23),
        freq="h",
        tz="UTC",
    )

    actual_times = pd.DatetimeIndex(
        pd.to_datetime(weather["time"], utc=True)
    ).sort_values()

    if not actual_times.equals(expected_times):
        raise ValueError(
            f"{location_id}: incomplete or invalid timestamps"
        )

    if not weather["location_id"].eq(location_id).all():
        raise ValueError(f"{location_id}: incorrect location ID")

    if weather[required_columns].isna().any().any():
        raise ValueError(f"{location_id}: missing weather values")

    if not weather["relative_humidity_2m"].between(0, 100).all():
        raise ValueError(f"{location_id}: invalid humidity")


def fetch_weather(
    location: pd.Series,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Retrieve hourly historical weather for one location."""

    params = {
        "latitude": float(location["latitude"]),
        "longitude": float(location["longitude"]),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(WEATHER_VARIABLES),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "kmh",
        "timezone": "GMT",
    }

    for attempt in range(max_retries):
        try:
            response = requests.get(
                API_URL,
                params=params,
                timeout=120,
            )

            response.raise_for_status()

            payload = response.json()

            weather = pd.DataFrame(payload["hourly"])

            weather.insert(
                0, "location_id", location["location_id"]
            )

            weather["time"] = pd.to_datetime(
                weather["time"], utc=True
            )

            validate_weather(
                weather,
                location["location_id"],
                start_date,
                end_date,
            )

            return weather

        except requests.RequestException as error:

            status = (
                error.response.status_code
                if error.response is not None
                else None
            )

            retryable = (
                status is None
                or status == 429
                or status >= 500
            )

            if not retryable or attempt == max_retries - 1:
                raise

            wait_seconds = 60 if status == 429 else 5 * (2 ** attempt)

            if error.response is not None:
                retry_after = error.response.headers.get(
                    "Retry-After", ""
                )

                if retry_after.isdigit():
                    wait_seconds = max(
                        wait_seconds, int(retry_after)
                    )

            print(
                f"Request failed for {location['location_id']}. "
                f"Retrying in {wait_seconds} seconds."
            )

            time.sleep(wait_seconds)

    raise RuntimeError("Weather extraction failed")


def load_or_fetch_weather(
    location: pd.Series,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> pd.DataFrame:
    """Load cached data or download it if unavailable."""

    WEATHER_CACHE.mkdir(parents=True, exist_ok=True)

    location_id = location["location_id"]

    cache_file = WEATHER_CACHE / (
        f"{location_id}_{start_date}_{end_date}.csv"
    )

    if cache_file.exists():
        weather = pd.read_csv(cache_file)

        weather["time"] = pd.to_datetime(
            weather["time"], utc=True
        )

        validate_weather(
            weather, location_id, start_date, end_date
        )

        print("  Loaded from cache")

        return weather

    weather = fetch_weather(
        location, start_date, end_date
    )

    weather.to_csv(cache_file, index=False)

    print("  Downloaded and cached")

    time.sleep(2)

    return weather


def extract_all_weather(
    locations: pd.DataFrame,
) -> pd.DataFrame:
    """Extract and combine weather for all locations."""

    datasets = []
    total = len(locations)

    for number, (_, location) in enumerate(
        locations.iterrows(), start=1
    ):

        print(
            f"[{number}/{total}] "
            f"{location['location']}, "
            f"{location['country']}"
        )

        weather = load_or_fetch_weather(location)

        datasets.append(weather)

        print(f"  Records: {len(weather):,}")

    combined = pd.concat(
        datasets, ignore_index=True
    )

    return combined


if __name__ == "__main__":

    locations = load_locations()

    print("FRUTECHO GLOBAL WEATHER EXTRACTION")
    print(f"Locations: {len(locations)}")
    print(f"Period: {START_DATE} to {END_DATE}")
    print()

    weather = extract_all_weather(locations)

    output_path = CACHE_DIR / "raw_weather.csv"

    weather.to_csv(output_path, index=False)

    print("\nGLOBAL EXTRACTION SUMMARY")
    print(f"Total records: {len(weather):,}")
    print(f"Locations: {weather['location_id'].nunique()}")
    print(f"Columns: {len(weather.columns)}")
    print(f"Missing values: {weather.isna().sum().sum()}")
    print(
        "Duplicate observations:",
        weather.duplicated(
            subset=["location_id", "time"]
        ).sum(),
    )

    print(f"\nSaved to: {output_path}")
    print("\nGLOBAL EXTRACTION SUCCESSFUL!")
