
"""
Frutecho Global Agricultural Transportation Risk
and Market Intelligence Pipeline.

Run:
    python code/project.py

Dashboard:
    python -m streamlit run code/dashboard.py
"""

from pathlib import Path
from time import perf_counter

from extract import load_locations, extract_all_weather
from transform import transform_weather
from analysis import run_analysis
from market import build_market_intelligence


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache"


def run_pipeline():
    """Execute the complete Frutecho data pipeline."""

    start = perf_counter()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FRUTECHO GLOBAL MARKET INTELLIGENCE PIPELINE")
    print("=" * 60)

    print("\nSTEP 1: Load agricultural locations")

    locations = load_locations()

    print(f"Locations: {len(locations)}")
    print(f"Markets: {locations['country'].nunique()}")
    print(f"Continents: {locations['continent'].nunique()}")

    print("\nSTEP 2: Extract historical weather")

    raw = extract_all_weather(locations)

    raw.to_csv(
        CACHE_DIR / "raw_weather.csv",
        index=False,
    )

    print(f"Raw observations: {len(raw):,}")

    print("\nSTEP 3: Transform weather data")

    processed = transform_weather(raw, locations)

    processed.to_csv(
        CACHE_DIR / "processed_weather.csv",
        index=False,
    )

    print(f"Processed observations: {len(processed):,}")
    print(f"Analytical columns: {len(processed.columns)}")
    print(f"Missing values: {processed.isna().sum().sum()}")

    print("\nSTEP 4: Generate analytical summaries")

    results = run_analysis(processed)

    for name, dataset in results.items():

        dataset.to_csv(
            CACHE_DIR / f"{name}.csv",
            index=False,
        )

        print(f"{name}: {len(dataset):,} rows")

    print("\nSTEP 5: Generate market intelligence")

    country_markets = build_market_intelligence(
        results["country_summary"]
    )

    location_markets = build_market_intelligence(
        results["location_summary"]
    )

    country_markets.to_csv(
        CACHE_DIR / "country_markets.csv",
        index=False,
    )

    location_markets.to_csv(
        CACHE_DIR / "location_markets.csv",
        index=False,
    )

    print("\nTOP FIVE CLIMATE OPPORTUNITIES")

    print(
        country_markets[
            [
                "market_rank",
                "country",
                "climate_opportunity_score",
            ]
        ]
        .head(5)
        .round(2)
        .to_string(index=False)
    )

    elapsed = perf_counter() - start

    print("\n" + "=" * 60)
    print("FRUTECHO PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Execution time: {elapsed:.2f} seconds")
    print("=" * 60)

    print("\nLaunch the dashboard with:")
    print("python -m streamlit run code/dashboard.py")

    return {
        "raw": raw,
        "processed": processed,
        **results,
        "country_markets": country_markets,
        "location_markets": location_markets,
    }


if __name__ == "__main__":
    run_pipeline()
