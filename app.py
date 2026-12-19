import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest

# ------------------------------------------------------------
# Electricity Theft & Shortfall Monitor
# Beginner-friendly demonstration application
# ------------------------------------------------------------

st.set_page_config(
    page_title="GridGuard | Electricity Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(135deg, #081426 0%, #10243b 55%, #142b3d 100%); color: #f4f7fb; }
      [data-testid="stSidebar"] { background: #0b192b; }
      [data-testid="stMetric"] {
        background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.12);
        padding: 16px; border-radius: 15px;
      }
      .hero {
        padding: 26px 28px; border-radius: 20px;
        background: linear-gradient(110deg, rgba(0,210,180,.20), rgba(40,130,255,.18));
        border: 1px solid rgba(255,255,255,.15); margin-bottom: 18px;
      }
      .hero h1 { margin: 0; font-size: 2.25rem; color: #ffffff; }
      .hero p { margin: 8px 0 0; color: #d2e5f5; font-size: 1rem; }
      div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
      .small-note { color: #b8c9d9; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

REQUIRED_COLUMNS = [
    "date", "feeder", "energy_received_kwh", "energy_billed_kwh"
]


def create_demo_data():
    """Create sample daily feeder data. Replace this with real, validated data."""
    rng = np.random.default_rng(12)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=30)
    feeders = ["FDR-01 North", "FDR-02 Central", "FDR-03 East",
               "FDR-04 South", "FDR-05 Industrial", "FDR-06 Rural"]
    rows = []

    for i, feeder in enumerate(feeders):
        base = 9000 + i * 1250
        for day_index, date in enumerate(dates):
            received = base + rng.normal(0, base * 0.035)
            loss_rate = 0.075 + rng.normal(0, 0.012)
            billed = received * (1 - loss_rate)

            # Add a few artificial anomalies for demonstration only.
            if feeder == "FDR-03 East" and day_index in [18, 19, 20, 21]:
                billed *= 0.68
            if feeder == "FDR-05 Industrial" and day_index == 25:
                received *= 1.32

            rows.append({
                "date": date,
                "feeder": feeder,
                "energy_received_kwh": round(max(received, 0), 2),
                "energy_billed_kwh": round(max(billed, 0), 2),
            })

    return pd.DataFrame(rows)


def prepare_data(raw_df):
    """Validate and calculate distribution shortfall metrics."""
    df = raw_df.copy()
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for column in ["energy_received_kwh", "energy_billed_kwh"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[(df["energy_received_kwh"] >= 0) & (df["energy_billed_kwh"] >= 0)]
    df = df[df["feeder"].astype(str).str.strip() != ""].copy()

    if df.empty:
        raise ValueError("No valid records remain after checking dates and energy values.")

    df["shortfall_kwh"] = df["energy_received_kwh"] - df["energy_billed_kwh"]
    df["loss_pct"] = np.where(
        df["energy_received_kwh"] > 0,
        100 * df["shortfall_kwh"] / df["energy_received_kwh"],
        np.nan,
    )

    # A negative shortfall can occur because of timing, data, or meter issues.
    df["loss_pct"] = df["loss_pct"].replace([np.inf, -np.inf], np.nan)
    df = df.sort_values(["feeder", "date"]).reset_index(drop=True)

    # Compare billed energy with the previous available reading for each feeder.
    df["billed_change_pct"] = (
        df.groupby("feeder")["energy_billed_kwh"]
          .pct_change() * 100
    )
    return df


def detect_anomalies(df, loss_threshold):
    """Combine transparent rules with an optional Isolation Forest model."""
    result = df.copy()
    result["rule_flag"] = (
        (result["loss_pct"] > loss_threshold)
        | (result["billed_change_pct"] <= -30)
        | (result["shortfall_kwh"] < 0)
    )

    feature_columns = ["loss_pct", "billed_change_pct"]
    features = result[feature_columns].replace([np.inf, -np.inf], np.nan)
    usable = features.dropna()

    result["ml_flag"] = False
    if len(usable) >= 10 and usable.nunique().min() > 1:
        model = IsolationForest(
            n_estimators=150,
            contamination=0.08,
            random_state=42,
        )
        predictions = model.fit_predict(usable)
        result.loc[usable.index, "ml_flag"] = predictions == -1

    result["investigate"] = result["rule_flag"] | result["ml_flag"]
    result["risk_level"] = np.select(
        [
            result["loss_pct"] > max(loss_threshold + 10, 25),
            result["investigate"],
        ],
        ["High", "Review"],
        default="Normal",
    )
    result["reason"] = np.select(
        [
            result["shortfall_kwh"] < 0,
            result["billed_change_pct"] <= -30,
            result["loss_pct"] > loss_threshold,
            result["ml_flag"],
        ],
        [
            "Negative shortfall: check timing or meter data",
            "Billed energy dropped by 30% or more",
            "Loss percentage exceeds selected threshold",
            "Unusual combination of readings detected by model",
        ],
        default="No rule-based anomaly detected",
    )
    return result


def format_kwh(value):
    return f"{value:,.0f} kWh"


# -------------------- Sidebar --------------------
st.sidebar.markdown("## ⚡ GRIDGUARD")
st.sidebar.caption("Electricity Loss Intelligence")
st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader("Upload feeder data (CSV)", type=["csv"])
loss_threshold = st.sidebar.slider(
    "Flag loss percentage above",
    min_value=1,
    max_value=50,
    value=15,
    help="This is a configurable screening threshold, not a legal theft threshold.",
)
tariff = st.sidebar.number_input(
    "Estimated tariff (currency per kWh)",
    min_value=0.0,
    value=35.0,
    step=1.0,
)
use_demo = st.sidebar.toggle("Use demonstration dataset", value=uploaded_file is None)

st.sidebar.markdown("---")
st.sidebar.markdown("**CSV format required**")
st.sidebar.code(
    "date,feeder,energy_received_kwh,energy_billed_kwh\\n"
    "2026-12-01,FDR-01,10000,8700",
    language="text",
)
st.sidebar.caption("One row per feeder per reading period. Use consistent units and dates.")

# -------------------- Load and process data --------------------
try:
    if uploaded_file is not None:
        source_df = pd.read_csv(uploaded_file)
        data_source = "Uploaded CSV"
    elif use_demo:
        source_df = create_demo_data()
        data_source = "Synthetic demonstration data"
    else:
        st.info("Upload a CSV file or turn on the demonstration dataset in the sidebar.")
        st.stop()

    df = prepare_data(source_df)
    df = detect_anomalies(df, loss_threshold)
except Exception as error:
    st.error(f"Could not process the data: {error}")
    st.stop()

# -------------------- Header --------------------
st.markdown(
    """
    <div class="hero">
      <h1>⚡ GridGuard Intelligence</h1>
      <p>AI-assisted electricity theft screening, distribution shortfall monitoring & loss analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(f"Data source: {data_source} · {len(df):,} valid records")

# -------------------- Filters --------------------
available_feeders = sorted(df["feeder"].astype(str).unique().tolist())
selected_feeders = st.multiselect(
    "Filter feeders",
    options=available_feeders,
    default=available_feeders,
)
if not selected_feeders:
    st.warning("Select at least one feeder to display the dashboard.")
    st.stop()

view = df[df["feeder"].isin(selected_feeders)].copy()

# -------------------- KPI cards --------------------
total_received = view["energy_received_kwh"].sum()
total_billed = view["energy_billed_kwh"].sum()
total_shortfall = view["shortfall_kwh"].sum()
overall_loss = (100 * total_shortfall / total_received) if total_received else 0
flagged_count = int(view["investigate"].sum())
estimated_value = total_shortfall * tariff

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Energy received", format_kwh(total_received))
c2.metric("Energy billed", format_kwh(total_billed))
c3.metric("Energy shortfall", format_kwh(total_shortfall))
c4.metric("Overall loss", f"{overall_loss:.1f}%")
c5.metric("Records to review", f"{flagged_count:,}")

st.caption(
    f"Indicative value of shortfall: {estimated_value:,.2f} "
    f"(based on the tariff entered; not a confirmed recoverable amount)."
)

# -------------------- Tabs --------------------
tab_overview, tab_flags, tab_ai, tab_data = st.tabs(
    ["📊 Overview", "🚨 Detection results", "🤖 Groq AI analyst", "📁 Data & export"]
)

with tab_overview:
    left, right = st.columns(2)
    with left:
        trend = (
            view.groupby("date", as_index=False)
                .agg(energy_received_kwh=("energy_received_kwh", "sum"),
                     energy_billed_kwh=("energy_billed_kwh", "sum"))
                .sort_values("date")
        )
        trend_long = trend.melt(
            id_vars="date",
            value_vars=["energy_received_kwh", "energy_billed_kwh"],
            var_name="measurement",
            value_name="energy_kwh",
        )
        fig = px.line(
            trend_long, x="date", y="energy_kwh", color="measurement",
            markers=True, title="Energy received vs billed over time",
            labels={"date": "Date", "energy_kwh": "Energy (kWh)", "measurement": ""},
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        feeder_summary = (
            view.groupby("feeder", as_index=False)
                .agg(received=("energy_received_kwh", "sum"),
                     billed=("energy_billed_kwh", "sum"),
                     shortfall=("shortfall_kwh", "sum"))
        )
        feeder_summary["loss_pct"] = np.where(
            feeder_summary["received"] > 0,
            100 * feeder_summary["shortfall"] / feeder_summary["received"],
            0,
        )
        fig2 = px.bar(
            feeder_summary.sort_values("loss_pct", ascending=False),
            x="feeder", y="loss_pct", color="loss_pct",
            title="Loss percentage by feeder",
            labels={"feeder": "Feeder", "loss_pct": "Loss (%)"},
            color_continuous_scale="Turbo",
        )
        fig2.add_hline(y=loss_threshold, line_dash="dash",
                       annotation_text=f"Review threshold: {loss_threshold}%")
        fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Feeder performance")
    st.dataframe(
        feeder_summary.sort_values("loss_pct", ascending=False).style.format({
            "received": "{:,.0f}", "billed": "{:,.0f}",
            "shortfall": "{:,.0f}", "loss_pct": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True,
    )

with tab_flags:
    st.markdown("### Records recommended for review")
    st.caption(
        "Flags indicate unusual readings for investigation. They do not prove electricity theft."
    )
    flagged = view[view["investigate"]].sort_values(
        ["risk_level", "loss_pct"], ascending=[True, False]
    )
    if flagged.empty:
        st.success("No records crossed the current screening rules.")
    else:
        display_columns = [
            "date", "feeder", "energy_received_kwh", "energy_billed_kwh",
            "shortfall_kwh", "loss_pct", "billed_change_pct",
            "risk_level", "reason",
        ]
        st.dataframe(
            flagged[display_columns].style.format({
                "energy_received_kwh": "{:,.0f}",
                "energy_billed_kwh": "{:,.0f}",
                "shortfall_kwh": "{:,.0f}",
                "loss_pct": "{:.1f}%",
                "billed_change_pct": "{:.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )
    st.markdown("**Suggested investigation checklist**")
    st.markdown(
        "- Verify meter accuracy and meter-reading dates.\n"
        "- Compare feeder input with downstream meter totals.\n"
        "- Check billing-cycle delays, missing readings, and data-entry errors.\n"
        "- Inspect the relevant network section using authorized field procedures.\n"
        "- Record evidence before making any enforcement decision."
    )

with tab_ai:
    st.markdown("### Ask Groq AI to explain the patterns")
    st.write(
        "The AI receives aggregated feeder statistics and flagged-record summaries, "
        "not the full customer-level dataset."
    )
    groq_key = st.text_input(
        "Groq API key",
        type="password",
        help="Get an API key from https://console.groq.com/ and do not commit it to GitHub.",
    )
    model_name = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    )
    question = st.text_area(
        "Your question",
        value="Summarize the main loss patterns, prioritize feeders for investigation, "
              "and suggest data checks before a field inspection.",
        height=100,
    )

    if st.button("✨ Generate AI analysis", type="primary"):
        if not groq_key:
            st.warning("Enter your Groq API key to use the AI analyst.")
        else:
            try:
                from groq import Groq

                summary = (
                    view.groupby("feeder", as_index=False)
                    .agg(
                        received_kwh=("energy_received_kwh", "sum"),
                        billed_kwh=("energy_billed_kwh", "sum"),
                        shortfall_kwh=("shortfall_kwh", "sum"),
                        flagged_records=("investigate", "sum"),
                    )
                )
                summary["loss_pct"] = np.where(
                    summary["received_kwh"] > 0,
                    100 * summary["shortfall_kwh"] / summary["received_kwh"],
                    0,
                )
                summary = summary.round(2).to_dict(orient="records")
                prompt = f"""
You are an electricity distribution data analyst.
Analyze the following aggregated feeder data and answer the user's question.
Distinguish measured facts from hypotheses. Do not claim that theft is proven.
Mention alternative explanations such as technical losses, meter faults, missing
readings, billing delays, and data quality issues. Recommend practical validation steps.
User question: {question}
Screening threshold: {loss_threshold} percent.
Feeder summary (JSON): {summary}
"""
                with st.spinner("Groq is analyzing the feeder summary..."):
                    client = Groq(api_key=groq_key)
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {
                                "role": "system",
                                "content": "You provide careful, evidence-based electricity "
                                           "distribution analytics. Never treat an anomaly as proof of theft.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.3,
                        max_tokens=1200,
                    )
                st.markdown(response.choices[0].message.content)
            except Exception as error:
                st.error(f"AI request failed: {error}")
                st.info("Check your API key, model name, internet connection, and Groq account access.")

with tab_data:
    st.markdown("### Processed dataset")
    st.dataframe(view, use_container_width=True, hide_index=True)
    csv_bytes = view.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download processed results as CSV",
        data=csv_bytes,
        file_name="gridguard_analysis.csv",
        mime="text/csv",
    )

st.divider()
st.markdown(
    '<p class="small-note">GridGuard is a learning prototype. Validate data quality, '
    'calibrate thresholds with domain experts, and verify all alerts before operational use.</p>',
    unsafe_allow_html=True,
)
