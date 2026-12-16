import OFDBAO_SVR as ofdbao
import AOA_SVR as aoa
import EGWO_SVR as egwo
import FDBARO_SVR as fdbaro
import WOA_SVR as woa
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.dates as mdates

from sklearn.ensemble import RandomForestRegressor

POP_SIZE = 20
MAX_ITER = 100
lower_bound = [1, 0.0001, 0.001]
upper_bound = [100, 10, 1]
dim = 3
window_size = 720   # 4320 for 180 days, 720 for 30 days
horizon = 1          # 24 for 24-hour-ahead, 1 for One-hour-ahead forecasting
step = 1           # 24 for 24 step, 1 for 1 step
REOPTIMIZE_EVERY_HOUR = 168 #168 for 1 weak with 1 step
y_true, y_pred = [], []
naive_1, naive_24, naive_168 = [], [], []
test_dates = []
best_fitness = []
# --- Helper Functions ---
def load_and_prepare_energy(file_path, label):
    df = pd.read_csv(file_path)
    df.columns = [c.strip() for c in df.columns]
    if 'datetime' not in df.columns:
        df.rename(columns={df.columns[0]: 'datetime'}, inplace=True)
    df['datetime'] = pd.to_datetime(df['datetime'],format='%Y-%m-%d %H:%M:%S', errors='coerce', utc=True)
    df.dropna(subset=['datetime'], inplace=True)
    usage_col = None
    for c in df.columns:
        if 'usage' in c.lower() or '(kw)' in c.lower():
            usage_col = c
            break
    if usage_col is None:
        raise ValueError(f"No usage column found in {file_path}")
    df = df[['datetime', usage_col]].copy()
    df[usage_col] = pd.to_numeric(df[usage_col], errors='coerce')
    # Align readings to hourly timestamps and average duplicate readings
    df['datetime'] = df['datetime'].dt.floor('h')
    df = df.ffill().reset_index()
    hourly = df.groupby('datetime')[usage_col].agg(['sum', 'count'])
    # Accept only complete hours containing 60 valid readings
    hourly.loc[hourly['count'] != 60, 'sum'] = np.nan
    hourly[usage_col] = hourly['sum'] / 60
    df = hourly[[usage_col]].reset_index()
    df.rename(columns={usage_col: f'usage_{label}'}, inplace=True)
    return df

def load_weather(file_path):
    df = pd.read_csv(file_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if 'datetime' not in df.columns:
        df.rename(columns={df.columns[0]: 'datetime'}, inplace=True)
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y-%m-%d %H:%M:%S', errors='coerce', utc=True)
   # df.dropna(subset=['datetime'], inplace=True)
    df['datetime'] = df['datetime'].dt.floor('h')
    # Handle duplicate hourly weather timestamps
    df = df.groupby('datetime', as_index=False).mean(numeric_only=True)
    return df
# --- Load Datasets ---
weather = load_weather("weather_dataset/Islamabad.csv")
energy_files = [
    ("energy_datasets/islamabad_House41.csv", "H1"),
    ("energy_datasets/islamabad_House42.csv", "H2"),
    ("energy_datasets/islamabad_House43.csv", "H3"),
    ("energy_datasets/islamabad_House44.csv", "H4"),
    ("energy_datasets/islamabad_House45.csv", "H5"),
    ("energy_datasets/islamabad_House46.csv", "H6"),
    ("energy_datasets/islamabad_House48.csv", "H7"),
    ("energy_datasets/islamabad_House49.csv", "H8")
]
# --- Merge all energy datasets by datetime ---
merged_energy = None
for file, label in energy_files:
    e = load_and_prepare_energy(file, label)
    merged_energy = (e if merged_energy is None
        else pd.merge(merged_energy, e, on='datetime', how='outer'))
print("1:", merged_energy.shape)
household_cols = [f'usage_H{i}' for i in range(1, 9)]
merged_energy[household_cols] = (merged_energy[household_cols].ffill(limit=2))
# Hourly average power (kW), not hourly sum
merged_energy = merged_energy.sort_values('datetime')
# Filter by date range, including the complete final day
start_date = pd.Timestamp('2023-11-01', tz='UTC')
end_date = pd.Timestamp('2024-10-31', tz='UTC')
merged_energy = merged_energy[
    (merged_energy['datetime'] >= start_date) &
    (merged_energy['datetime'] < end_date)]
# --- Merge with weather ---
weather = weather[
    (weather['datetime'] >= start_date) &
    (weather['datetime'] < end_date)]

print("After household merging:", merged_energy.shape)

combined = pd.merge(weather, merged_energy, on='datetime', how='inner')

print("After weather merging:", combined.shape)

# Create a complete hourly timeline so that shift(1) represents
full_hours = pd.date_range(start=start_date,end=end_date - pd.Timedelta(hours=1),freq='h')
combined = (combined.set_index('datetime').reindex(full_hours).rename_axis('datetime').reset_index())

print("After reindexing:", combined.shape)

weather_cols = ['temperature', 'humidity', 'dew', 'precipitation', 'wind speed', 'wind direction', 'pressure', 
                'solar radiation', 'solar energy', 'uv index']
# 2. RANDOM FOREST IMPUTATION
target_households = ['usage_H3', 'usage_H4', 'usage_H6']
other_households = [col for col in household_cols if col not in target_households]
available_weather_cols = [col for col in weather_cols if col in combined.columns]
# Temporal predictors
combined['hour_sin'] = np.sin(2 * np.pi * combined['datetime'].dt.hour / 24)
combined['hour_cos'] = np.cos(2 * np.pi * combined['datetime'].dt.hour / 24)
combined['day_sin'] = np.sin(2 * np.pi * combined['datetime'].dt.dayofweek / 7)
combined['day_cos'] = np.cos(2 * np.pi * combined['datetime'].dt.dayofweek / 7)
combined['month'] = combined['datetime'].dt.month
# Predictor variables
rf_features = (other_households + available_weather_cols + ['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month'])
# Missing period
missing_start = pd.Timestamp('2023-11-06 10:00:00', tz='UTC')
missing_end = pd.Timestamp('2023-11-08 23:00:00', tz='UTC')
missing_period = ((combined['datetime'] >= missing_start) & (combined['datetime'] <= missing_end))
# Train separate RF models for H3, H4 and H6
for target in target_households:
    print(f"\nRandom Forest imputation: {target}")
    train_mask = (combined[target].notna() & combined[rf_features].notna().all(axis=1))
    predict_mask = (missing_period & combined[target].isna() & combined[rf_features].notna().all(axis=1))
    X_train = combined.loc[train_mask, rf_features]
    y_train = combined.loc[train_mask, target]
    X_predict = combined.loc[predict_mask, rf_features]
    print("Training observations:", len(X_train))
    print("Missing observations to predict:", len(X_predict))
    if len(X_predict) != 62:
        raise ValueError(
            f"{target}: Expected 62 missing records, "
            f"but only {len(X_predict)} have complete predictors. "
            "Check missing predictor values.")
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    predictions = rf.predict(X_predict)
    # Replace only missing observations
    combined.loc[predict_mask, target] = predictions
    print("Successfully imputed:", predict_mask.sum())
# Verify imputation
combined[household_cols] = (combined[household_cols].ffill(limit=2))
print("\nMissing values after RF imputation:")
print(combined[target_households].isna().sum())
# Calculate total household consumption
combined['TotalUsage'] = combined[household_cols].sum(axis=1, min_count=len(household_cols))
print("\nTotalUsage missing values:", combined['TotalUsage'].isna().sum())
# Shift historical observed weather variables by one hour
vailable_weather_cols = [col for col in weather_cols if col in combined.columns]
combined[available_weather_cols] = (combined[available_weather_cols].shift(1))
# Naive forecasting baselines
combined['Naive_1'] = combined['TotalUsage'].shift(1)
combined['Naive_24'] = combined['TotalUsage'].shift(24)
combined['Naive_168'] = combined['TotalUsage'].shift(168)

combined['Usage_lag_1h'] = combined['TotalUsage'].shift(1)
combined['Usage_lag_24h'] = combined['TotalUsage'].shift(24)
combined['Usage_lag_168h'] = combined['TotalUsage'].shift(168)
# Remove incomplete rows after feature construction
combined.replace([np.inf, -np.inf], np.nan, inplace=True)

missing_times = combined.loc[combined[['usage_H3', 'usage_H4', 'usage_H6']].isna().all(axis=1), 'datetime']
combined.dropna(inplace=True)

combined = combined.sort_values('datetime').reset_index(drop=True)
y = combined['TotalUsage']
X = combined.drop(columns=['datetime', 'TotalUsage', 'index','Naive_1', 'Naive_24', 'Naive_168', 
                           'usage_H1','usage_H2','usage_H3','usage_H4','usage_H5','usage_H6','usage_H7','usage_H8','usage_H9','usage_H10'],errors='ignore')
# Ensure that all model inputs are numeric
X = X.select_dtypes(include=[np.number])
best_params = None
# --- Rolling Window Forecasting ---
for ii in range(1):
    for i in range(window_size, len(X) - horizon + 1, step):
    #for i in range(window_size + horizon, len(X) - horizon, step):
        #if(i%1000 == 0):
        print(i)
        #For 1 hour ahead
        X_train = X.iloc[i - window_size:i]
        y_train = y.iloc[i - window_size:i]
        X_test = X.iloc[i:i + horizon]
        y_test = y.iloc[i:i + horizon]
        #For 24 hours ahead
        #X_train = X.iloc[i - window_size - horizon + 1 : i - horizon + 1]
        #y_train = y.iloc[i - window_size + 1 : i + 1]
        #X_test = X.iloc[i:i + 1]
        ## Actual consumption 24 hours after the forecast origin
        #y_test = y.iloc[i + horizon:i + horizon + 1]
        
        # Outer training-window scaling for final SVR model
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        #optimize_now = (best_params is None)
        optimize_now = (best_params is None or (i - window_size) % REOPTIMIZE_EVERY_HOUR == 0)
        if optimize_now:
            #OFDBAO
            best_C, best_gamma, best_epsilon, iterations, convCurve, best_FF = (ofdbao.OFDBAO(X_train, X_test, y_train, y_test, POP_SIZE, MAX_ITER, lower_bound, upper_bound, dim, i))
            #AOA
            #best_C, best_gamma, best_epsilon, iterations, convCurve, best_FF = (aoa.AOA(X_train, X_test, y_train, y_test, POP_SIZE, MAX_ITER, lower_bound, upper_bound, dim, i))
            #EGWO
            #best_C, best_gamma, best_epsilon, iterations, convCurve, best_FF = (egwo.EGWO(X_train, X_test, y_train, y_test, POP_SIZE, MAX_ITER, lower_bound, upper_bound, dim, i))
            #FDBARO
            #best_C, best_gamma, best_epsilon, iterations, convCurve, best_FF = (fdbaro.FDBARO(X_train, X_test, y_train, y_test, POP_SIZE, MAX_ITER, lower_bound, upper_bound, dim, i))
            #WOA
            #best_C, best_gamma, best_epsilon, iterations, convCurve, best_FF = (woa.WOA(X_train, X_test, y_train, y_test, POP_SIZE, MAX_ITER, lower_bound, upper_bound, dim, i))
            
            best_params = (float(best_C),float(best_gamma),float(best_epsilon))
            print("Parameters:",best_params)
            best_fitness.append(best_FF)
        best_C, best_gamma, best_epsilon = best_params
        # Train final SVR using the optimized parameters
        svr = SVR(C=best_C, gamma=best_gamma, epsilon=best_epsilon)
        svr.fit(X_train_scaled, y_train)
        prediction = svr.predict(X_test_scaled)
        y_true.append(y_test.values[0])
        y_pred.append(prediction[0])
        # Store forecasts from the same test timestamps
        naive_1.append(combined['Naive_1'].iloc[i])
        naive_24.append(combined['Naive_24'].iloc[i]) #For 24 hours: 1+horizon or 24
        naive_168.append(combined['Naive_168'].iloc[i])#For 24 hours: 1+horizon or 24
        test_dates.append(combined['datetime'].iloc[i]) #For 24 hours: 1+horizon or 24
print("Fitness: ", best_fitness)
# --- Evaluation Metrics ---
def calculate_metrics(actual, predicted):
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)
    actual = np.array(actual)
    predicted = np.array(predicted)
    mask = actual != 0
    #Conventinal Mape
    mape_value = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    return rmse, mae, r2, mape_value
# OFDBAO-SVR results
rmse, mae, r2, mape_value = calculate_metrics(y_true, y_pred)
print("\nTest Results: OFDBAO-SVR")
print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"R2:   {r2:.4f}")
print(f"MAPE: {mape_value:.2f}%")
# Baseline results
for name, baseline in [
    ('Persistence (t-1)', naive_1),
    ('Seasonal Naive (t-24)', naive_24),
    ('Seasonal Naive (t-168)', naive_168)]:
    b_rmse, b_mae, b_r2, b_mape = calculate_metrics(y_true, baseline)
    print(f"\n{name}")
    print(f"RMSE: {b_rmse:.4f}")
    print(f"MAE:  {b_mae:.4f}")
    print(f"R2:   {b_r2:.4f}")
    print(f"MAPE: {b_mape:.2f}%")
# --- Actual vs Predicted Plot ---
#dates = combined['datetime'].iloc[window_size:window_size + len(y_true)]
dates = pd.to_datetime(test_dates)
plt.figure(figsize=(7, 4), dpi=350)
plt.plot(dates[:500], y_true[:500], color='k', label='Actual')
plt.plot(dates[:500], y_pred[:500], color='brown', label='Predicted', linestyle='--')
plt.ylabel('Total Usage (kWh)')
plt.legend()
plt.grid(True)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))
plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=10))
plt.gcf().autofmt_xdate()
plt.tight_layout()
plt.show()
# --- Residual Plot ---
residuals = np.array(y_true) - np.array(y_pred)
plt.figure(figsize=(7, 4), dpi=350)
plt.scatter(y_pred, residuals, alpha=0.6, color='blue', edgecolor='k')
plt.axhline(0, color='r', linestyle='--', linewidth=2)
plt.ylabel('Residuals')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
# --- Actual vs Predicted Scatter Plot ---
plt.figure(figsize=(7, 4), dpi=350)
plt.scatter(np.array(y_true), np.array(y_pred), alpha=0.6, color='blue', edgecolor='k')
min_val = min(np.min(y_true), np.min(y_pred))
max_val = max(np.max(y_true), np.max(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.xlabel("Actual Consumption (kWh)")
plt.ylabel("Predicted Consumption (kWh)")
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()