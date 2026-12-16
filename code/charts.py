
"""
Interactive Plotly visualizations for the Frutecho
Global Agricultural Transportation Risk Dashboard.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def make_market_ranking(
    markets: pd.DataFrame,
) -> go.Figure:
    """Rank markets by climate opportunity."""

    df = markets.sort_values(
        "climate_opportunity_score",
        ascending=True,
    )

    fig = px.bar(
        df,
        x="climate_opportunity_score",
        y="country",
        orientation="h",
        color="climate_opportunity_score",
        color_continuous_scale="Greens",
        title="Global Climate Opportunity Ranking",
        labels={
            "country": "Market",
            "climate_opportunity_score": (
                "Climate opportunity (%)"
            ),
        },
        hover_data=[
            "heat_need_score",
            "technology_suitability_score",
            "equivalent_opportunity_hours",
        ],
    )

    fig.update_layout(
        height=650,
        coloraxis_showscale=False,
    )

    return fig


def make_opportunity_matrix(
    markets: pd.DataFrame,
    heat_threshold: float = 25,
    suitability_threshold: float = 50,
) -> go.Figure:
    """Compare heat exposure and cooling suitability."""

    fig = px.scatter(
        markets,
        x="heat_need_score",
        y="technology_suitability_score",
        color="continent",
        hover_name="country",
        hover_data=["climate_opportunity_score"],
        title="Heat Exposure vs. Cooling Suitability",
        labels={
            "heat_need_score": (
                "Annual hours above 80 F (%)"
            ),
            "technology_suitability_score": (
                "Compatible hot hours (%)"
            ),
        },
    )

    fig.update_traces(marker_size=12)

    fig.add_vline(
        x=heat_threshold,
        line_dash="dash",
        line_color="gray",
    )

    fig.add_hline(
        y=suitability_threshold,
        line_dash="dash",
        line_color="gray",
    )

    fig.update_layout(height=550)

    return fig


def make_global_map(
    locations: pd.DataFrame,
) -> go.Figure:
    """Map sampled agricultural locations."""

    fig = px.scatter_geo(
        locations,
        lat="latitude",
        lon="longitude",
        color="climate_opportunity_score",
        hover_name="location",
        hover_data=[
            "country",
            "heat_need_score",
            "technology_suitability_score",
            "market_rank",
        ],
        color_continuous_scale="Viridis",
        projection="natural earth",
        title="Global Agricultural Cooling Opportunities",
        labels={
            "climate_opportunity_score": (
                "Climate opportunity (%)"
            ),
        },
    )

    fig.update_traces(marker_size=10)

    fig.update_geos(
        showland=True,
        showcountries=True,
    )

    fig.update_layout(height=550)

    return fig


def make_seasonal_heatmap(
    monthly: pd.DataFrame,
    metric: str = "pct_above_80",
) -> go.Figure:
    """Display monthly environmental conditions."""

    df = monthly.copy()

    df["location_label"] = (
        df["location"] + ", " + df["country"]
    )

    pivot = df.pivot_table(
        index="location_label",
        columns="month",
        values=metric,
    ).reindex(columns=range(1, 13))

    pivot.columns = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec",
    ]

    metric_labels = {
        "pct_above_80": "Hours above 80 F (%)",
        "hot_avg_wbd": "Hot-hour wet-bulb depression (F)",
        "pct_target_80": "Compatible hot hours (%)",
    }

    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels={
            "x": "Month",
            "y": "Agricultural location",
            "color": metric_labels.get(metric, metric),
        },
        title="Seasonal Agricultural Conditions",
    )

    fig.update_layout(
        height=max(400, len(pivot) * 22)
    )

    return fig


def make_seasonal_trend(
    monthly: pd.DataFrame,
) -> go.Figure:
    """Compare monthly temperatures by location."""

    df = monthly.sort_values("month")

    fig = px.line(
        df,
        x="month",
        y="avg_temperature",
        color="location",
        markers=True,
        title="Monthly Average Ambient Temperature",
        labels={
            "month": "Month",
            "avg_temperature": "Temperature (F)",
            "location": "Location",
        },
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(1, 13)),
        ticktext=[
            "Jan", "Feb", "Mar", "Apr",
            "May", "Jun", "Jul", "Aug",
            "Sep", "Oct", "Nov", "Dec",
        ],
    )

    return fig


def make_cooling_scenarios(
    markets: pd.DataFrame,
) -> go.Figure:
    """Compare hypothetical cooling effectiveness."""

    df = markets[
        [
            "country",
            "pct_target_40",
            "pct_target_60",
            "pct_target_80",
        ]
    ].copy()

    df = df.rename(
        columns={
            "pct_target_40": "40% effectiveness",
            "pct_target_60": "60% effectiveness",
            "pct_target_80": "80% effectiveness",
        }
    )

    long = df.melt(
        id_vars="country",
        var_name="scenario",
        value_name="compatible_hot_hours",
    )

    fig = px.bar(
        long,
        x="country",
        y="compatible_hot_hours",
        color="scenario",
        barmode="group",
        title="Hypothetical Evaporative Cooling Scenarios",
        labels={
            "country": "Market",
            "compatible_hot_hours": (
                "Compatible hot hours (%)"
            ),
            "scenario": "Cooling scenario",
        },
    )

    fig.update_layout(height=500)

    return fig
