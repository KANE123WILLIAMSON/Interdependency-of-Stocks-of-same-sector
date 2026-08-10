from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose, STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import acorr_ljungbox

from sklearn.metrics import mean_absolute_error, mean_squared_error

class DecompositionTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, period=30):
        self.period = period

    def fit(self, X, y=None):

        self.decompositions_ = {}

        for column in X.columns:

            result = seasonal_decompose(
                X[column],
                model="additive",
                period=self.period
            )

            self.decompositions_[column] = {
                "trend": result.trend,
                "seasonal": result.seasonal,
                "residual": result.resid
            }

        return self

    def transform(self, X):

        n = len(X.columns)

        fig, axes = plt.subplots(
            n, 3,
            figsize=(18, 4 * n)
        )

        # Handle the case of one stock
        if n == 1:
            axes = [axes]

        for i, column in enumerate(X.columns):

            decomposition = self.decompositions_[column]

            axes[i][0].plot(decomposition["trend"])
            axes[i][0].set_title(f"{column} - Trend")

            axes[i][1].plot(decomposition["seasonal"])
            axes[i][1].set_title(f"{column} - Seasonality")

            axes[i][2].plot(decomposition["residual"])
            axes[i][2].set_title(f"{column} - Residual")

        plt.tight_layout()
        plt.show()

        return X

class STLTransformer(BaseEstimator, TransformerMixin):

        def __init__(self, period=60):
            self.period = period

        def fit(self, X, y=None):

            self.results_ = {}

            for column in X.columns:
                self.results_[column] = STL(
                    X[column],
                    period=self.period
                ).fit()

            return self

        def transform(self, X):

            for column, result in self.results_.items():
                fig = result.plot()
                fig.set_size_inches(12, 8)
                fig.suptitle(f"STL Decomposition - {column}", y=1.02)

                plt.tight_layout()
                plt.show()

            return X

class StationarityTransformer(BaseEstimator, TransformerMixin):

            def fit(self, X, y=None):

                self.d_ = {}
                self.series_ = {}

                for column in X.columns:

                    print(f"\n{'=' * 50}")
                    print(f"Stationarity Test: {column}")
                    print(f"{'=' * 50}")

                    series = X[column].dropna()
                    d = 0

                    while d < 2:

                        adf_p = adfuller(series)[1]

                        kpss_p = kpss(
                            series,
                            regression="c"
                        )[1]

                        print(f"d = {d}")
                        print("ADF  :", adf_p)
                        print("KPSS :", kpss_p)

                        # Stationary if:
                        # ADF p < 0.05
                        # KPSS p > 0.05

                        if adf_p < 0.05 and kpss_p > 0.05:
                            break

                        series = series.diff().dropna()
                        d += 1

                    self.d_[column] = d
                    self.series_[column] = series

                    print(f"Selected d for {column}: {d}")

                return self

            def transform(self, X):

                n = len(X.columns)

                fig, axes = plt.subplots(
                    n,
                    1,
                    figsize=(12, 4 * n)
                )

                # Handle one-column case
                if n == 1:
                    axes = [axes]

                for i, column in enumerate(X.columns):
                    axes[i].plot(self.series_[column])
                    axes[i].set_title(
                        f"{column} - Stationary Series (d={self.d_[column]})"
                    )
                    axes[i].set_xlabel("Time")
                    axes[i].set_ylabel("Value")

                plt.tight_layout()
                plt.show()

                return X
class ACFPACFTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, lags=30):
        self.lags = lags

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        for column in X.columns:

            series = X[column].dropna()

            fig, ax = plt.subplots(1, 2, figsize=(14, 5))

            # ACF
            plot_acf(
                series,
                lags=self.lags,
                ax=ax[0]
            )
            ax[0].set_title(f"{column} - ACF")

            # PACF
            plot_pacf(
                series,
                lags=self.lags,
                method="ywm",
                ax=ax[1]
            )
            ax[1].set_title(f"{column} - PACF")

            plt.tight_layout()
            plt.show()

        return X
class VAREstimator(BaseEstimator):

    def __init__(
        self,
        lags=1,
        train_ratio=0.8,
        min_move=0.005
    ):
        self.lags = lags
        self.train_ratio = train_ratio
        self.min_move = min_move

    # ---------------------------------------------------------
    # GET PRICE DATA
    # Handles normal DataFrame and yfinance MultiIndex
    # ---------------------------------------------------------

    def _get_price_data(self, X):

        # yfinance MultiIndex:
        # [Price, Ticker]
        if isinstance(X.columns, pd.MultiIndex):

            if "Close" in X.columns.get_level_values(0):

                prices = X["Close"]

            else:

                raise ValueError(
                    "Close prices not found in MultiIndex dataframe."
                )

        else:

            prices = X.copy()

        prices = prices.apply(
            pd.to_numeric,
            errors="coerce"
        )

        prices = prices.dropna()

        prices.index = pd.to_datetime(
            prices.index
        )

        return prices

    # ---------------------------------------------------------
    # CONVERT PRICE -> PERCENTAGE RETURNS
    # ---------------------------------------------------------

    def _get_returns(self, prices):

        returns = prices.pct_change().dropna()

        return returns

    # ---------------------------------------------------------
    # FIT
    # ---------------------------------------------------------

    def fit(self, X, y=None):

        prices = self._get_price_data(X)

        returns = self._get_returns(prices)

        # -----------------------------------------------------
        # GRANGER CAUSALITY
        # -----------------------------------------------------

        from statsmodels.tsa.stattools import grangercausalitytests

        self.granger_results_ = []

        stocks = list(returns.columns)

        for cause in stocks:

            for target in stocks:

                if cause == target:
                    continue

                try:
                    test_result = grangercausalitytests(
                        returns[[target, cause]],
                        maxlag=5,
                        verbose=False
                    )

                    # Find the lag with the lowest p-value
                    best_lag = min(
                        range(1, 6),
                        key=lambda lag:
                        test_result[lag][0]["ssr_ftest"][1]
                    )

                    best_p_value = test_result[
                        best_lag
                    ][0]["ssr_ftest"][1]

                    self.granger_results_.append({
                        "Cause": cause,
                        "Target": target,
                        "Best Lag": best_lag,
                        "P_Value": best_p_value
                    })

                except Exception:
                    # Skip a pair if Granger testing fails
                    continue

        self.granger_results_ = pd.DataFrame(
            self.granger_results_
        )

        if not self.granger_results_.empty:

            # Keep only statistically significant relationships
            self.significant_granger_ = (
                self.granger_results_[
                    self.granger_results_["P_Value"] < 0.05
                ]
                .sort_values(
                    by="P_Value",
                    ascending=True
                )
                .reset_index(drop=True)
            )

            # Top 5 strongest significant relationships
            self.top_5_granger_ = (
                self.significant_granger_
                .head(5)
                .copy()
            )

            # Unique cause stocks among top 5
            self.unique_cause_stocks_ = (
                self.top_5_granger_["Cause"]
                .drop_duplicates()
                .tolist()
            )

        else:

            self.significant_granger_ = pd.DataFrame(
                columns=[
                    "Cause",
                    "Target",
                    "Best Lag",
                    "P_Value"
                ]
            )

            self.top_5_granger_ = (
                self.significant_granger_.copy()
            )

            self.unique_cause_stocks_ = []

        split = int(
            len(returns) * self.train_ratio
        )

        # Store data
        self.train_prices_ = prices.iloc[:split + 1].copy()

        self.test_prices_ = prices.iloc[split + 1:].copy()

        self.train_returns_ = returns.iloc[:split].copy()

        self.test_returns_ = returns.iloc[split:].copy()

        # Store stock names
        self.columns_ = list(
            prices.columns
        )

        # -----------------------------------------------------
        # FIT VAR
        # -----------------------------------------------------

        self.model_ = VAR(
            self.train_returns_
        )

        self.result_ = self.model_.fit(
            self.lags
        )

        return self

    # ---------------------------------------------------------
    # CONVERT RETURNS -> PRICES
    # ---------------------------------------------------------

    def _return_to_price(
        self,
        current_prices,
        predicted_returns,
        history
    ):

        predicted_returns = predicted_returns.copy()

        # Apply minimum movement logic
        for column in self.columns_:

            if abs(
                predicted_returns[column]
            ) < self.min_move:

                recent_returns = (
                    history[column]
                    .pct_change()
                    .dropna()
                )

                # Recent momentum
                momentum = (
                    recent_returns
                    .tail(5)
                    .mean()
                )

                # Historical volatility
                volatility = (
                    recent_returns
                    .std()
                )

                # Minimum meaningful movement
                movement = max(
                    self.min_move,
                    0.25 * volatility
                )

                # Determine direction
                if momentum > 0:

                    predicted_returns[column] = movement

                elif momentum < 0:

                    predicted_returns[column] = -movement

                else:

                    last_return = (
                        recent_returns.iloc[-1]
                    )

                    if last_return >= 0:

                        predicted_returns[column] = movement

                    else:

                        predicted_returns[column] = -movement

        # Price = current price × (1 + return)

        predicted_prices = (
            current_prices *
            (1 + predicted_returns)
        )

        return predicted_prices

    # ---------------------------------------------------------
    # WALK-FORWARD PREDICTION
    # ---------------------------------------------------------

    def predict(self, X=None):

        history = self.train_prices_.copy()

        predictions = []

        for index, actual_prices in self.test_prices_.iterrows():

            # Convert history to returns

            history_returns = (
                history
                .pct_change()
                .dropna()
            )

            # Fit VAR again using expanded history

            model = VAR(
                history_returns
            )

            result = model.fit(
                self.lags
            )

            # -------------------------------------------------
            # Predict ONE next time step
            # -------------------------------------------------

            lagged_values = (
                history_returns
                .values[-self.lags:]
            )

            predicted_return = (
                result
                .forecast(
                    lagged_values,
                    steps=1
                )[0]
            )

            predicted_return = pd.Series(
                predicted_return,
                index=self.columns_
            )

            # Current prices

            current_prices = (
                history.iloc[-1]
            )

            # Convert predicted returns
            # to predicted prices

            predicted_prices = (
                self._return_to_price(
                    current_prices,
                    predicted_return,
                    history
                )
            )

            predictions.append(
                predicted_prices
            )

            # Add ACTUAL prices to history
            # for next walk-forward step

            history.loc[index] = (
                actual_prices
            )

        return pd.DataFrame(
            predictions,
            index=self.test_prices_.index,
            columns=self.columns_
        )

    # ---------------------------------------------------------
    # SCORE
    # ---------------------------------------------------------

    def score(self, X=None, y=None):

        forecast = self.predict()

        print("\nMODEL PERFORMANCE\n")

        scores = {}

        for column in self.columns_:

            actual = self.test_prices_[column]

            predicted = forecast[column]

            mae = mean_absolute_error(
                actual,
                predicted
            )

            rmse = np.sqrt(
                mean_squared_error(
                    actual,
                    predicted
                )
            )

            scores[column] = {
                "MAE": mae,
                "RMSE": rmse
            }

            print(
                f"{column}"
            )

            print(
                f"MAE  : {mae:.4f}"
            )

            print(
                f"RMSE : {rmse:.4f}"
            )

            print()

        # -----------------------------------------------
        # Plot each stock
        # -----------------------------------------------

        for column in self.columns_:

            plt.figure(
                figsize=(12, 6)
            )

            plt.plot(
                self.train_prices_[column],
                label="Train"
            )

            plt.plot(
                self.test_prices_[column],
                label="Actual"
            )

            plt.plot(
                forecast.index,
                forecast[column],
                label="Forecast"
            )

            plt.title(
                f"{column} - VAR Forecast"
            )

            plt.legend()

            plt.show()

        # Return negative average RMSE
        # because sklearn expects higher score = better

        average_rmse = np.mean(
            [
                scores[col]["RMSE"]
                for col in self.columns_
            ]
        )

        return -average_rmse

    # ---------------------------------------------------------
    # NEXT TRADING DAY PREDICTION
    # ---------------------------------------------------------

    def predict_next_day(self, X):

        prices = self._get_price_data(X)

        current_prices = (
            prices.iloc[-1]
        )

        # Calculate returns

        returns = (
            prices
            .pct_change()
            .dropna()
        )

        # Fit VAR

        model = VAR(
            returns
        )

        result = model.fit(
            self.lags
        )

        # Last lag observations

        lagged_values = (
            returns.values[-self.lags:]
        )

        # Predict next-day returns

        predicted_return = (
            result
            .forecast(
                lagged_values,
                steps=1
            )[0]
        )

        predicted_return = pd.Series(
            predicted_return,
            index=prices.columns
        )

        # Convert returns -> prices

        predicted_prices = (
            self._return_to_price(
                current_prices,
                predicted_return,
                prices
            )
        )

        expected_change = (
            (
                predicted_prices -
                current_prices
            )
            / current_prices
        ) * 100

        print(
            "\nNEXT TRADING DAY FORECAST\n"
        )

        for column in prices.columns:

            print(
                f"{column}"
            )

            print(
                f"Current Price   : "
                f"{current_prices[column]:.2f}"
            )

            print(
                f"Predicted Price : "
                f"{predicted_prices[column]:.2f}"
            )

            print(
                f"Predicted Return: "
                f"{expected_change[column]:.2f}%"
            )

            print()

        return predicted_prices

    # ---------------------------------------------------------
    # BUY / HOLD / SELL
    # ---------------------------------------------------------

    def trading_signal(
        self,
        X,
        threshold=2.0
    ):

        prices = self._get_price_data(X)

        current_prices = (
            prices.iloc[-1]
        )

        predicted_prices = (
            self.predict_next_day(X)
        )

        expected_change = (
            (
                predicted_prices -
                current_prices
            )
            / current_prices
        ) * 100

        signals = {}

        for column in prices.columns:

            if expected_change[column] > threshold:

                signal = "BUY"

            elif expected_change[column] < -threshold:

                signal = "SELL"

            else:

                signal = "HOLD"

            signals[column] = {
                "current_price":
                    current_prices[column],

                "predicted_price":
                    predicted_prices[column],

                "expected_change":
                    expected_change[column],

                "signal":
                    signal
            }

        return signals
    def return_comparison(self):

      # Get walk-forward predictions
      forecast_prices = self.predict()

      # Convert actual and predicted prices to returns
      actual_returns = (
          self.test_prices_
          .pct_change()
          .dropna()
      )

      predicted_returns = (
          forecast_prices
          .pct_change()
          .dropna()
      )

      # Align dates
      common_index = actual_returns.index.intersection(
          predicted_returns.index
      )

      actual_returns = actual_returns.loc[common_index]
      predicted_returns = predicted_returns.loc[common_index]

      # Create comparison table
      comparison = pd.DataFrame(
          index=common_index
      )

      for column in self.columns_:

          comparison[f"Actual {column}"] = (
              actual_returns[column]
          )

          comparison[f"Pred {column}"] = (
              predicted_returns[column]
          )

      comparison.index.name = "Date"

      return comparison



    # ---------------------------------------------------------
    # ACTUAL VS PREDICTED RETURNS
    # ---------------------------------------------------------

    def return_comparison(self):

        # Get walk-forward predicted prices
        forecast_prices = self.predict()

        # Actual returns
        actual_returns = (
            self.test_prices_
            .pct_change()
            .dropna()
        )

        # Predicted returns
        predicted_returns = (
            forecast_prices
            .pct_change()
            .dropna()
        )

        # Align dates
        common_index = (
            actual_returns.index
            .intersection(predicted_returns.index)
        )

        actual_returns = actual_returns.loc[common_index]
        predicted_returns = predicted_returns.loc[common_index]

        comparison = pd.DataFrame(
            index=common_index
        )

        for column in self.columns_:

            comparison[f"Actual {column}"] = (
                actual_returns[column]
            )

            comparison[f"Pred {column}"] = (
                predicted_returns[column]
            )

        comparison.index.name = "Date"

        return comparison
