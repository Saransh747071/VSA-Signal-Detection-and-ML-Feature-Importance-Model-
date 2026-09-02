import requests
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns


def fetch_binance_data(symbol="BTCUSDT", interval="1h", limit=1000):
    url = "https://api.binance.com/api/v3/klines"
    parameters = {"symbol": symbol, "interval": interval, "limit": limit}

    response = requests.get(url, params=parameters)
    data = response.json()

    columns = ['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume',
               'Close_Time', 'Quote_Asset_Volume', 'Trades',
               'Taker_Buy_Base', 'Taker_Buy_Quote', 'Ignore']

    df = pd.DataFrame(data, columns=columns)

    df = df[['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']]
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='ms')

    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = df[col].astype(float)

    return df


def calculate_axis_variables(df, lookback=20):
    data = df.copy()
    epsilon = 1e-8

    # Axis-1 normalised spread
    data['Spread'] = data['High'] - data['Low']
    data['Norm_Spread'] = data['Spread'] / data['Spread'].rolling(window=lookback).mean()

    # Axis-2 normalised volume
    data['Norm_Volume'] = data['Volume'] / data['Volume'].rolling(window=lookback).mean()

    # Axis-3 close position
    data['ClosePosition'] = (data['Close'] - data['Low']) / (data['High'] - data['Low'] + epsilon)

    # Axis-4 Delta_Price
    data['delta_p'] = (data['Close'] - data['Open']) / (data['Spread'] + epsilon)

    # Axis-5 Effort Value
    data['EV'] = data['Norm_Spread'] * data['Norm_Volume']

    # FIX: drop rolling-window warm-up NaNs here, AFTER all rolling features are
    # computed. Doing this before the rolling calcs (or not at all) lets NaN
    # comparisons in generate_VSA_signals() silently evaluate to False -> 0,
    # mislabeling undefined warm-up rows as "no signal" instead of dropping them.
    data = data.dropna()

    return data


def generate_VSA_signals(df):
    data = df.copy()

    # Bullish Signals
    data['Bull_Test'] = np.where(
        (data['Norm_Spread'] < 0.7) & (data['Norm_Volume'] < 0.7) & (data['ClosePosition'] > 0.8), 1, 0)
    data['No_Supply'] = np.where(
        (data['Norm_Spread'] < 0.7) & (data['Norm_Volume'] < 0.7) &
        ((data['ClosePosition'] > 0.45) & (data['ClosePosition'] < 0.75)), 1, 0)

    # Bearish Signals
    data['selling_climax'] = np.where(
        (data['Norm_Spread'] > 1.5) & (data['Norm_Volume'] > 2.0) & (data['ClosePosition'] < 0.3), 1, 0)
    data['Buying_climax'] = np.where(
        (data['Norm_Spread'] > 1.5) & (data['Norm_Volume'] > 2.0) & (data['ClosePosition'] > 0.7), 1, 0)
    data['upthrust'] = np.where(
        (data['Norm_Spread'] > 1.5) & (data['Norm_Volume'] > 1.5) & (data['ClosePosition'] < 0.35), 1, 0)

    # FIX: "no demand" requires LOW volume (absence of buying interest), not high.
    # Was: Norm_Volume > 0.7 (didn't constrain toward low volume at all)
    data['no_demand'] = np.where(
        (data['Norm_Spread'] < 0.7) & (data['Norm_Volume'] < 0.7) & (data['ClosePosition'] > 0.7), 1, 0)

    return data


def target_labels(df, forward_window=5, threshold=0.005):
    data = df.copy()
    data['Future_Close'] = data['Close'].shift(-forward_window)
    data['Future_Return'] = (data['Future_Close'] - data['Close']) / data['Close']
    data['Target_Bull'] = np.where(data['Future_Return'] > threshold, 1, 0)

    data = data.dropna()

    return data


def train_vsa_model(df):
    feature_cols = ['Bull_Test', 'No_Supply', 'selling_climax',
                     'Buying_climax', 'upthrust', 'no_demand']

    X = df[feature_cols]
    y = df['Target_Bull']
    print(f"\nClass balance in full dataset: {df['Target_Bull'].value_counts().to_dict()}")
    print(f"Class balance ratio: {df['Target_Bull'].mean():.4f} (fraction bullish)")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    predictions = rf_model.predict(X_test)

    probs = rf_model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    print(f"\nROC-AUC (threshold-independent separability): {auc:.4f}")
    print("\n--- Model Evaluation ---")
    print(classification_report(y_test, predictions))

    print("\n--- Baseline Comparison ---")
    majority_class = y_train.mode()[0]
    baseline_preds = pd.Series(majority_class, index=y_test.index)
    baseline_accuracy = (baseline_preds == y_test).mean()
    model_accuracy = (predictions == y_test).mean()
    print(f"Majority-class baseline accuracy: {baseline_accuracy:.4f}")
    print(f"Model accuracy: {model_accuracy:.4f}")
    print(f"Model {'beats' if model_accuracy > baseline_accuracy else 'DOES NOT beat'} the baseline.")

    importances = pd.Series(rf_model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False)

    print("\n--- VSA Signal Predictive Power (Feature Importance) ---")
    print(importances)

    return rf_model


def plot_feature_importance(importances):
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances.values, y=importances.index, hue=importances.index, palette='viridis', legend=False)

    plt.title('VSA Signal Predictive Power (Which signals actually matter?)', fontsize=14, pad=15)
    plt.xlabel('Importance Weight (Adding up to 1.0)', fontsize=12)
    plt.ylabel('VSA Signals', fontsize=12)

    plt.tight_layout()
    #plt.show()


def plot_price_with_signals(df, target_signal='No_Supply', lookback_bars=220):
    recent_data = df.tail(lookback_bars).copy()

    plt.figure(figsize=(14, 7))

    # 1. Plot the price line
    plt.plot(recent_data['Timestamp'], recent_data['Close'], label='BTCUSDT Close Price',
              color='lightgrey', linewidth=1.5)

    # 2. Find the exact times the signal fired (where value == 1)
    signal_triggered = recent_data[recent_data[target_signal] == 1]

    # 3. Draw a green arrow on the chart at those exact timestamps
    plt.scatter(signal_triggered['Timestamp'], signal_triggered['Close'] * 0.995,
                color='lime', marker='^', s=150, zorder=5,
                label=f'{target_signal} Signal')

    plt.title(f'Bitcoin Price vs {target_signal} (Last {lookback_bars} Hours)', fontsize=16, pad=15)
    plt.xlabel('Date / Time', fontsize=12)
    plt.ylabel('Price (USDT)', fontsize=12)
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.2)

    plt.tight_layout()
    #plt.show()


if __name__ == "__main__":
    raw_data = fetch_binance_data(symbol="BTCUSDT", interval="1h", limit=1000)
    processed_data = calculate_axis_variables(raw_data, lookback=20)
    signal_data = generate_VSA_signals(processed_data)
    labeled_data = target_labels(signal_data, forward_window=5, threshold=0.005)
    model = train_vsa_model(labeled_data)

    feature_cols = ['Bull_Test', 'No_Supply', 'selling_climax',
                     'Buying_climax', 'upthrust', 'no_demand']
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)

    plot_feature_importance(importances)
    plot_price_with_signals(labeled_data, target_signal='No_Supply', lookback_bars=200)
