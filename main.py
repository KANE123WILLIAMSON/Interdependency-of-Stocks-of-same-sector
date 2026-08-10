import streamlit as st
import pickle
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import grangercausalitytests

from Custom_updated import (
    DecompositionTransformer,
    STLTransformer,
    StationarityTransformer,
    ACFPACFTransformer,
    VAREstimator
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Stock Market Analysis",
    page_icon="📈",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: bold;
        margin-top: 20px;
    }

    .subtitle {
        text-align: center;
        font-size: 20px;
        margin-bottom: 40px;
    }

    .sector-title {
        font-size: 28px;
        font-weight: bold;
        margin-top: 30px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# MAIN HEADING
# =========================================================

st.markdown(
    '<div class="main-title">📈 Stock Market Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Explore stock market trends and relationships across different sectors'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# LOAD PICKLED PIPELINE
# =========================================================

@st.cache_resource
def load_pipeline():

    with open("pipeline_var.pkl", "rb") as f:
        pipeline = pickle.load(f)

    return pipeline


pipe = load_pipeline()


# =========================================================
# SECTOR STOCKS
# =========================================================

SECTOR_STOCKS = {

    "Technology": {
        "Apple": "AAPL",
        "Google": "GOOGL",
        "Meta": "META",
        "Netflix": "NFLX",
        "Amazon": "AMZN"
    },

    "Energy": {
        "Exxon Mobil": "XOM",
        "Chevron": "CVX",
        "ConocoPhillips": "COP",
        "EOG Resources": "EOG",
        "SLB": "SLB"
    },

    "Finance": {
        "JPMorgan": "JPM",
        "Bank of America": "BAC",
        "Goldman Sachs": "GS",
        "Morgan Stanley": "MS",
        "BlackRock": "BLK"
    },

    "Construction": {
        "Caterpillar": "CAT",
        "Deere": "DE",
        "Vulcan Materials": "VMC",
        "Martin Marietta Materials": "MLM",
        "Quanta Services": "PWR"
    }
}


# =========================================================
# GET SECTOR DATA FROM YAHOO FINANCE
# =========================================================

def get_sector_data(sector):

    tickers = list(
        SECTOR_STOCKS[sector].values()
    )

    data = yf.download(
        tickers,
        start="2020-01-01",
        end=None,
        auto_adjust=False,
        progress=False
    )

    # Get closing prices
    close_data = data["Close"].copy()

    # Handle MultiIndex if returned by yfinance
    if isinstance(close_data.columns, pd.MultiIndex):

        close_data.columns = (
            close_data.columns
            .get_level_values(-1)
        )

    # Rename ticker columns to company names
    ticker_to_name = {
        ticker: name
        for name, ticker in SECTOR_STOCKS[sector].items()
    }

    close_data = close_data.rename(
        columns=ticker_to_name
    )

    # Remove missing values
    close_data = close_data.dropna()

    return close_data


# =========================================================
# GRANGER CAUSALITY FUNCTION
# =========================================================

def calculate_granger_causality(data, max_lag=5):

    """
    Calculate pairwise Granger causality.

    For every Cause -> Target pair:

        1. Calculate percentage returns.
        2. Test lags 1 through max_lag.
        3. Find the lag with the lowest p-value.
        4. Store the corresponding p-value.
        5. Return the top 5 relationships.

    Returns:

        top_5
        unique_cause_stocks
    """

    # =====================================================
    # CONVERT PRICES TO RETURNS
    # =====================================================

    returns = data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    returns = returns.pct_change().dropna()

    # Remove infinite values
    returns = returns.replace(
        [float("inf"), float("-inf")],
        pd.NA
    ).dropna()

    # Get stock/company names dynamically
    stocks = returns.columns.tolist()

    # Lists for results and errors
    errors = []
    results = []


    # =====================================================
    # TEST EVERY CAUSE -> TARGET COMBINATION
    # =====================================================

    for cause in stocks:

        for target in stocks:

            # A stock cannot cause itself
            if cause == target:
                continue

            try:

                # -----------------------------------------
                # Data for this pair
                # -----------------------------------------

                pair_data = returns[
                    [target, cause]
                ].dropna()

                # Need enough observations
                if len(pair_data) <= max_lag + 1:

                    errors.append(
                        f"{cause} -> {target}: "
                        "Not enough observations"
                    )

                    continue


                # -----------------------------------------
                # Granger Causality Test
                # -----------------------------------------

                test_result = grangercausalitytests(
                    pair_data,
                    maxlag=max_lag,
                    verbose=False
                )


                # -----------------------------------------
                # Find lag with lowest p-value
                # -----------------------------------------

                best_lag = min(
                    range(1, max_lag + 1),
                    key=lambda lag:
                    test_result[lag][0]["ssr_ftest"][1]
                )


                # -----------------------------------------
                # Get best p-value
                # -----------------------------------------

                best_p_value = test_result[
                    best_lag
                ][0]["ssr_ftest"][1]


                # -----------------------------------------
                # Store result
                # -----------------------------------------

                results.append(
                    {
                        "Cause": cause,
                        "Target": target,
                        "Best Lag": best_lag,
                        "P_Value": best_p_value
                    }
                )


            except Exception as e:

                errors.append(
                    f"{cause} -> {target}: {str(e)}"
                )


    # =====================================================
    # DISPLAY ERRORS
    #
    # IMPORTANT:
    # This is OUTSIDE both for loops.
    # Therefore errors appear only ONCE.
    # =====================================================

    if errors:

        with st.expander(
            "Granger calculation errors"
        ):

            for error in errors:

                st.write(
                    "⚠️",
                    error
                )


    # =====================================================
    # CREATE RESULTS DATAFRAME
    # =====================================================

    results_df = pd.DataFrame(
        results
    )


    # =====================================================
    # SORT BY LOWEST P-VALUE
    # =====================================================

    if not results_df.empty:

        results_df = results_df.sort_values(
            by="P_Value",
            ascending=True
        ).reset_index(
            drop=True
        )


    # =====================================================
    # TOP 5 RELATIONSHIPS
    # =====================================================

    top_5 = results_df.head(
        5
    ).copy()


    # =====================================================
    # UNIQUE CAUSE STOCKS
    # =====================================================

    if not top_5.empty:

        unique_cause_stocks = (
            top_5[
                "Cause"
            ]
            .drop_duplicates()
            .tolist()
        )

    else:

        unique_cause_stocks = []


    # =====================================================
    # RETURN RESULTS
    # =====================================================

    return (
        top_5,
        unique_cause_stocks
    )


# =========================================================
# SECTOR SELECTION
# =========================================================

st.markdown(
    "### Select a Sector"
)

sector = st.selectbox(
    "Sector",
    [
        "Construction",
        "Finance",
        "Technology",
        "Energy"
    ],
    index=None,
    placeholder="Choose a sector...",
    label_visibility="collapsed"
)


# =========================================================
# SELECTED SECTOR
# =========================================================

if sector:

    st.markdown(
        f"""
        <div class="sector-title">
            {sector} Sector
        </div>
        """,
        unsafe_allow_html=True
    )


    # =====================================================
    # DOWNLOAD DATA
    # =====================================================

    with st.spinner(
        f"Downloading {sector} stock data..."
    ):

        df = get_sector_data(
            sector
        )


    # =====================================================
    # CHECK DATA
    # =====================================================

    if df.empty:

        st.error(
            "No stock data could be downloaded."
        )

        st.stop()


    # =====================================================
    # DOWNLOAD SUCCESS
    # =====================================================

    st.success(
        f"Successfully downloaded data for "
        f"{len(df.columns)} stocks."
    )


    # =====================================================
    # SHOW STOCKS IN SELECTED SECTOR
    # =====================================================

    st.subheader(
        "Stocks in Selected Sector"
    )

    stock_columns = st.columns(
        len(df.columns)
    )


    for i, company in enumerate(
        df.columns
    ):

        with stock_columns[i]:

            st.metric(
                company,
                f"${df[company].iloc[-1]:.2f}"
            )


    # =====================================================
    # FIT VAR PIPELINE
    # =====================================================

    with st.spinner(
        "Fitting VAR model..."
    ):

        pipe.fit(
            df
        )


    # =====================================================
    # GET VAR MODEL
    # =====================================================

    var_model = pipe.named_steps[
        "var"
    ]


    # =====================================================
    # GENERATE WALK-FORWARD FORECAST
    # =====================================================

    with st.spinner(
        "Generating predictions..."
    ):

        forecast = var_model.predict()


    # =====================================================
    # GRANGER CAUSALITY
    # =====================================================

    with st.spinner(
        "Calculating Granger predictive relationships..."
    ):

        (
            top_5,
            unique_cause_stocks
        ) = calculate_granger_causality(
            df,
            max_lag=5
        )


    # =====================================================
    # STORE GRANGER RESULTS IN VAR MODEL
    # =====================================================

    var_model.top_5_granger_ = (
        top_5
    )

    var_model.unique_cause_stocks_ = (
        unique_cause_stocks
    )


    # =====================================================
    # PREDICTION CHARTS
    # =====================================================

    st.subheader(
        "VAR Stock Price Predictions"
    )


    for company in df.columns:

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )


        # -------------------------------------------------
        # Training data
        # -------------------------------------------------

        ax.plot(
            var_model.train_prices_[company],
            label="Train"
        )


        # -------------------------------------------------
        # Actual test data
        # -------------------------------------------------

        ax.plot(
            var_model.test_prices_[company],
            label="Actual"
        )


        # -------------------------------------------------
        # Predicted data
        # -------------------------------------------------

        ax.plot(
            forecast.index,
            forecast[company],
            label="Predicted",
            linewidth=0.3
        )


        ax.set_title(
            f"{company} - VAR Forecast"
        )

        ax.set_xlabel(
            "Date"
        )

        ax.set_ylabel(
            "Price"
        )

        ax.legend()

        ax.grid(
            alpha=0.2
        )

        st.pyplot(
            fig
        )

        plt.close(
            fig
        )


    # =====================================================
    # LATEST ACTUAL VS PREDICTED
    # =====================================================

    st.subheader(
        "Latest Prediction vs Actual"
    )


    latest_date = forecast.index[-1]


    for company in df.columns:

        predicted_value = float(
            forecast.loc[
                latest_date,
                company
            ]
        )


        actual_value = float(
            var_model.test_prices_.loc[
                latest_date,
                company
            ]
        )


        difference = (
            predicted_value
            -
            actual_value
        )


        # -------------------------------------------------
        # Percentage error
        # -------------------------------------------------

        if actual_value != 0:

            percentage_error = (
                difference
                /
                actual_value
            ) * 100

        else:

            percentage_error = 0


        st.markdown(
            f"### {company}"
        )


        col1, col2, col3, col4 = st.columns(
            4
        )


        # -------------------------------------------------
        # Actual
        # -------------------------------------------------

        with col1:

            st.metric(
                "Actual Value",
                f"{actual_value:.2f}"
            )


        # -------------------------------------------------
        # Predicted
        # -------------------------------------------------

        with col2:

            st.metric(
                "Predicted Value",
                f"{predicted_value:.2f}"
            )


        # -------------------------------------------------
        # Prediction Error
        # -------------------------------------------------

        with col3:

            st.metric(
                "Prediction Error",
                f"{difference:.2f}"
            )


        # -------------------------------------------------
        # Error %
        # -------------------------------------------------

        with col4:

            st.metric(
                "Error %",
                f"{percentage_error:.2f}%"
            )


    # =====================================================
    # GRANGER CAUSALITY RESULTS
    #
    # THIS SECTION RUNS ONLY ONCE
    # AFTER ALL STOCK PREDICTIONS.
    # =====================================================

    st.subheader(
        "Top 5 Predictive Relationships"
    )


    # =====================================================
    # IF GRANGER RESULTS EXIST
    # =====================================================

    if not top_5.empty:

        # Create display copy
        display_top_5 = top_5.copy()


        # Rename p-value
        display_top_5 = display_top_5.rename(
            columns={
                "P_Value": "P-Value"
            }
        )


        # -------------------------------------------------
        # DISPLAY TOP 5 ONLY ONCE
        # -------------------------------------------------

        st.dataframe(
            display_top_5,
            use_container_width=True,
            hide_index=True
        )


        # -------------------------------------------------
        # EXPLANATION
        # -------------------------------------------------

        st.caption(
            "Lower p-values indicate stronger statistical "
            "evidence that the past returns of the Cause "
            "stock contain predictive information about "
            "the Target stock."
        )


        # =================================================
        # CAUSE STOCKS
        # =================================================

        st.subheader(
            "Cause Stocks"
        )


        # -------------------------------------------------
        # IF CAUSE STOCKS ARE AVAILABLE
        # -------------------------------------------------

        if len(
            unique_cause_stocks
        ) > 0:

            st.write(
                "Stocks appearing as the Cause in the "
                "top 5 predictive relationships:"
            )


            # -------------------------------------------------
            # DISPLAY CAUSE STOCKS ONLY ONCE
            # -------------------------------------------------

            for stock in unique_cause_stocks:

                st.markdown(
                    f"### 🔹 {stock}"
                )


        # -------------------------------------------------
        # GRANGER EXISTS BUT CAUSE DATA IS EMPTY
        # -------------------------------------------------

        else:

            st.info(
                "Granger predictive relationships were "
                "found, but no cause-stock data is available."
            )


    # =====================================================
    # NO GRANGER RESULTS
    # =====================================================

    else:

        st.info(
            "No Granger predictive relationships "
            "could be calculated for this sector."
        )


# =========================================================
# INITIAL PAGE MESSAGE
# =========================================================

else:

    st.info(
        "Please select a sector from the dropdown "
        "above to begin the analysis."
    )