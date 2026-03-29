import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
try:
    from prophet import Prophet
except:
    pass
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    tf_installed = True
except ImportError:
    tf_installed = False

# Setup Page Config
st.set_page_config(page_title="VoltVision Forecast", layout="wide", page_icon="⚡")

# Custom CSS for Premium Fintech Dark Mode
st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    h1, h2, h3 { color: #58a6ff !important; font-family: 'Inter', sans-serif; }
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    .stButton>button {
        background: linear-gradient(90deg, #1f6feb 0%, #3fb950 100%);
        color: white; border: none; border-radius: 8px; padding: 0.5rem 1rem;
        font-weight: bold; transition: all 0.3s ease;
    }
    .stButton>button:hover { transform: scale(1.02); box-shadow: 0 4px 15px rgba(31, 111, 235, 0.4); }
    [data-testid="stMetricValue"] { color: #58a6ff; }
</style>
""", unsafe_allow_html=True)

st.title("⚡ Stock Market Price Forecasting using Time Series Analysis and Deep Learning")
st.markdown("Advanced Stock Market Analysis & Deep Learning Predictions utilizing ARIMA, SARIMA, Prophet, and LSTM.")

# --------- DataLoader ---------
@st.cache_data
def load_data(file_path_or_buffer):
    try:
        df = pd.read_csv(file_path_or_buffer)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(by='date')
        return df
    except Exception as e:
        return None

# Sidebar Configuration
st.sidebar.header("Data Configuration")
uploaded_file = st.sidebar.file_uploader("Upload Custom Dataset (CSV)", type="csv")

if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    df = load_data("all_stocks_5yr.csv")

if df is None or df.empty:
    st.error("Failed to load data. Please ensure 'all_stocks_5yr.csv' is in the directory or upload a file.")
    st.stop()

# Company Selection
companies = sorted(df['Name'].unique())
selected_company = st.sidebar.selectbox("Select Company Ticker", companies, index=companies.index('AAPL') if 'AAPL' in companies else 0)

# Filter Data
company_data = df[df['Name'] == selected_company].copy()

# Date Range Slider
min_date = company_data['date'].min()
max_date = company_data['date'].max()

st.sidebar.subheader("Visualization Date Range")
start_date = st.sidebar.date_input("Start Date", min_date, min_value=min_date, max_value=max_date)
end_date = st.sidebar.date_input("End Date", max_date, min_value=min_date, max_value=max_date)

filtered_data = company_data[(company_data['date'] >= pd.to_datetime(start_date)) & (company_data['date'] <= pd.to_datetime(end_date))]

if filtered_data.empty:
    st.warning("No data available for the selected date range.")
    st.stop()

# --------- EDA Section ---------
st.header(f"📊 Market Overview: {selected_company}")

m1, m2, m3, m4 = st.columns(4)
latest_data = filtered_data.iloc[-1]
prev_data = filtered_data.iloc[-2] if len(filtered_data) > 1 else latest_data

close_diff = latest_data['close'] - prev_data['close']
close_pct = (close_diff / prev_data['close']) * 100

m1.metric("Latest Close", f"${latest_data['close']:.2f}", f"{close_diff:.2f} ({close_pct:.2f}%)")
m2.metric("Open", f"${latest_data['open']:.2f}")
m3.metric("High / Low", f"${latest_data['high']:.2f} / ${latest_data['low']:.2f}")
m4.metric("Volume", f"{int(latest_data['volume']):,}")

# Charts Tab
tab1, tab2, tab3 = st.tabs(["Candlestick & Volume", "Time Series Trend", "Seasonal Decomposition"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=filtered_data['date'],
                open=filtered_data['open'],
                high=filtered_data['high'],
                low=filtered_data['low'],
                close=filtered_data['close'],
                name='Candlestick'))
    fig.update_layout(title=f"{selected_company} Price Movement", template="plotly_dark", height=600, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Volume Chart
    fig_vol = px.bar(filtered_data, x='date', y='volume', title="Trading Volume", template="plotly_dark", color_discrete_sequence=['#58a6ff'])
    fig_vol.update_layout(height=300)
    st.plotly_chart(fig_vol, use_container_width=True)

with tab2:
    fig_ts = px.line(filtered_data, x='date', y='close', title=f"{selected_company} Closing Price Trend", template="plotly_dark")
    fig_ts.update_traces(line=dict(color='#3fb950', width=2))
    st.plotly_chart(fig_ts, use_container_width=True)

with tab3:
    st.subheader("Time Series Decomposition (Multiplicative)")
    if len(filtered_data) > 252:
        try:
            decomposition = seasonal_decompose(filtered_data['close'], model='multiplicative', period=252)
            
            fig_decomp = go.Figure()
            fig_decomp.add_trace(go.Scatter(x=filtered_data['date'], y=decomposition.trend, name="Trend", line=dict(color='#ff7b72')))
            fig_decomp.add_trace(go.Scatter(x=filtered_data['date'], y=decomposition.seasonal, name="Seasonality", line=dict(color='#79c0ff')))
            fig_decomp.add_trace(go.Scatter(x=filtered_data['date'], y=decomposition.resid, name="Residuals", line=dict(color='#d2a8ff'), mode='markers', marker=dict(size=3)))
            
            fig_decomp.update_layout(title="Trend, Seasonality & Residuals", template="plotly_dark", height=600)
            st.plotly_chart(fig_decomp, use_container_width=True)
        except Exception as e:
            st.error(f"Could not perform decomposition: {e}")
    else:
        st.warning("Not enough data points for annual decomposition (need > 252 days).")

# --------- Forecasting Section ---------
st.markdown("---")
st.header("🤖 Advanced Price Forecasting")

st.sidebar.header("Forecast Settings")
forecast_days = st.sidebar.slider("Forecast Horizon (Days)", 15, 90, 30)
selected_models = st.sidebar.multiselect("Select Models to Train", ["ARIMA", "SARIMA", "Prophet", "LSTM"], default=["Prophet"])

if st.sidebar.button("Run Models & Forecast", type="primary"):
    if not selected_models:
        st.warning("Please select at least one model to train.")
    else:
        with st.spinner("Training models... This may take a moment. Grab a coffee ☕"):
            # Prepare Data for Modeling
            ts_data = company_data[['date', 'close']].set_index('date').sort_index()
            train_frac = 0.8
            train_size = int(len(ts_data) * train_frac)
            train = ts_data.iloc[:train_size]
            test = ts_data.iloc[train_size:]
            
            results = []
            forecasts = {}
            export_dfs = {}
            
            # --- 1. ARIMA ---
            if "ARIMA" in selected_models:
                st.toast("Training ARIMA...")
                arima_model = ARIMA(train['close'], order=(5,1,0))
                arima_fit = arima_model.fit()
                arima_pred = arima_fit.forecast(steps=len(test))
                
                # Future Forecast
                arima_future_fit = ARIMA(ts_data['close'], order=(5,1,0)).fit()
                arima_future = arima_future_fit.forecast(steps=forecast_days)
                future_dates = pd.date_range(ts_data.index[-1] + pd.Timedelta(days=1), periods=forecast_days, freq='B')
                arima_future.index = future_dates
                forecasts['ARIMA'] = arima_future
                
                results.append({
                    "Model": "ARIMA",
                    "MAE": mean_absolute_error(test['close'], arima_pred),
                    "RMSE": np.sqrt(mean_squared_error(test['close'], arima_pred)),
                    "MSE": mean_squared_error(test['close'], arima_pred)
                })
                
            # --- 2. SARIMA ---
            if "SARIMA" in selected_models:
                st.toast("Training SARIMA...")
                sarima_model = SARIMAX(train['close'], order=(2,1,2), seasonal_order=(1,1,1,12), enforce_stationarity=False, enforce_invertibility=False)
                sarima_fit = sarima_model.fit(disp=False)
                sarima_pred = sarima_fit.forecast(steps=len(test))
                
                # Future Forecast
                sarima_future_fit = SARIMAX(ts_data['close'], order=(2,1,2), seasonal_order=(1,1,1,12), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                sarima_future = sarima_future_fit.forecast(steps=forecast_days)
                future_dates = pd.date_range(ts_data.index[-1] + pd.Timedelta(days=1), periods=forecast_days, freq='B')
                sarima_future.index = future_dates
                forecasts['SARIMA'] = sarima_future
                
                results.append({
                    "Model": "SARIMA",
                    "MAE": mean_absolute_error(test['close'], sarima_pred),
                    "RMSE": np.sqrt(mean_squared_error(test['close'], sarima_pred)),
                    "MSE": mean_squared_error(test['close'], sarima_pred)
                })
                
            # --- 3. Prophet ---
            if "Prophet" in selected_models:
                if 'prophet' not in sys.modules:
                    st.error("Prophet library is not installed.")
                else:
                    st.toast("Training Prophet...")
                    df_prophet = ts_data.reset_index().rename(columns={'date': 'ds', 'close': 'y'})
                    m = Prophet(daily_seasonality=False, yearly_seasonality=True, weekly_seasonality=True)
                    m.fit(df_prophet.iloc[:train_size])
                    
                    future_test = m.make_future_dataframe(periods=len(test))
                    forecast_test = m.predict(future_test)
                    prophet_pred = forecast_test['yhat'].iloc[-len(test):].values
                    
                    results.append({
                        "Model": "Prophet",
                        "MAE": mean_absolute_error(test['close'], prophet_pred),
                        "RMSE": np.sqrt(mean_squared_error(test['close'], prophet_pred)),
                        "MSE": mean_squared_error(test['close'], prophet_pred)
                    })
                    
                    # Future Forecast
                    m_full = Prophet(daily_seasonality=False, yearly_seasonality=True, weekly_seasonality=True)
                    m_full.fit(df_prophet)
                    future_full = m_full.make_future_dataframe(periods=forecast_days)
                    forecast_full = m_full.predict(future_full)
                    
                    # Store Prophet output
                    forecasts['Prophet'] = forecast_full.tail(forecast_days)
                
            # --- 4. LSTM ---
            if "LSTM" in selected_models:
                if not tf_installed:
                    st.error("TensorFlow is not installed, so LSTM forecasting is unavailable.")
                else:
                    st.toast("Training LSTM (15 Epochs)...")
                scaler = MinMaxScaler(feature_range=(0,1))
                scaled_data = scaler.fit_transform(ts_data[['close']])
                
                time_step = 60
                if len(scaled_data) > time_step * 2:
                    train_data = scaled_data[:train_size]
                    test_data = scaled_data[train_size - time_step:]
                    
                    def create_ds(dataset, ts):
                        X, Y = [], []
                        for i in range(len(dataset)-ts-1):
                            X.append(dataset[i:(i+ts), 0])
                            Y.append(dataset[i+ts, 0])
                        return np.array(X), np.array(Y)
                    
                    X_train, y_train = create_ds(train_data, time_step)
                    X_test, y_test = create_ds(test_data, time_step)
                    
                    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
                    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
                    
                    model = Sequential()
                    model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
                    model.add(LSTM(50, return_sequences=False))
                    model.add(Dense(25))
                    model.add(Dense(1))
                    model.compile(optimizer='adam', loss='mean_squared_error')
                    model.fit(X_train, y_train, batch_size=64, epochs=15, verbose=0)
                    
                    test_predict = model.predict(X_test, verbose=0)
                    test_predict = scaler.inverse_transform(test_predict)
                    actual_y_test = scaler.inverse_transform(y_test.reshape(-1, 1))
                    
                    results.append({
                        "Model": "LSTM",
                        "MAE": mean_absolute_error(actual_y_test, test_predict),
                        "RMSE": np.sqrt(mean_squared_error(actual_y_test, test_predict)),
                        "MSE": mean_squared_error(actual_y_test, test_predict)
                    })
                    
                    # Future Prediction
                    x_input = scaled_data[-time_step:].reshape(1, -1)
                    temp_input = list(x_input)
                    temp_input = temp_input[0].tolist()
                    
                    lst_output = []
                    n_steps = time_step
                    i = 0
                    while(i < forecast_days):
                        if(len(temp_input) > time_step):
                            x_input = np.array(temp_input[1:])
                            x_input = x_input.reshape(1, -1)
                            x_input = x_input.reshape((1, n_steps, 1))
                            yhat = model.predict(x_input, verbose=0)
                            temp_input.extend(yhat[0].tolist())
                            temp_input = temp_input[1:]
                            lst_output.extend(yhat.tolist())
                            i += 1
                        else:
                            x_input = x_input.reshape((1, n_steps, 1))
                            yhat = model.predict(x_input, verbose=0)
                            temp_input.extend(yhat[0].tolist())
                            lst_output.extend(yhat.tolist())
                            i += 1
                    
                    future_dates = pd.date_range(ts_data.index[-1] + pd.Timedelta(days=1), periods=forecast_days, freq='B')
                    lstm_future = scaler.inverse_transform(lst_output)
                    forecasts['LSTM'] = pd.Series(lstm_future.flatten(), index=future_dates[:len(lstm_future)])
                else:
                    st.warning("Not enough data for LSTM with time_step=60.")

            # --- Display Results ---
            if len(results) > 0:
                res_df = pd.DataFrame(results).set_index('Model')
                
                st.subheader("🏆 Model Evaluation")
                col1, col2 = st.columns(2)
                
                with col1:
                    # Highlight lowest RMSE
                    st.dataframe(res_df.style.highlight_min(color='#238636', axis=0), use_container_width=True)
                
                with col2:
                    fig_rmse = px.bar(res_df.reset_index(), x='Model', y='RMSE', color='Model', title="RMSE Comparison", template="plotly_dark")
                    st.plotly_chart(fig_rmse, use_container_width=True)

                # --- Forecast Plot ---
                st.subheader(f"🔮 {forecast_days}-Day Future Forecast Comparison")
                
                fig_fc = go.Figure()
                # Plot last 100 days of history for context
                hist = ts_data.tail(100)
                fig_fc.add_trace(go.Scatter(x=hist.index, y=hist['close'], name='Historical Close', line=dict(color='white', width=2)))
                
                colors = {'ARIMA': '#ff7b72', 'SARIMA': '#d2a8ff', 'Prophet': '#3fb950', 'LSTM': '#58a6ff'}
                
                for m_name in selected_models:
                    if m_name in forecasts:
                        if m_name == 'Prophet':
                            fc_df = forecasts['Prophet']
                            # Confidence Intervals
                            fig_fc.add_trace(go.Scatter(
                                x=fc_df['ds'].tolist() + fc_df['ds'].tolist()[::-1],
                                y=fc_df['yhat_upper'].tolist() + fc_df['yhat_lower'].tolist()[::-1],
                                fill='toself',
                                fillcolor='rgba(63, 185, 80, 0.2)',
                                line=dict(color='rgba(255,255,255,0)'),
                                hoverinfo="skip",
                                name='Prophet CI'
                            ))
                            fig_fc.add_trace(go.Scatter(x=fc_df['ds'], y=fc_df['yhat'], name='Prophet Forecast', line=dict(color=colors['Prophet'], dash='dash')))
                            
                            export_dfs[m_name] = fc_df[['ds', 'yhat']].rename(columns={'ds': 'Date', 'yhat': 'Prophet_Price'}).set_index('Date')
                        else:
                            fc_series = forecasts[m_name]
                            fig_fc.add_trace(go.Scatter(x=fc_series.index, y=fc_series.values, name=f'{m_name} Forecast', line=dict(color=colors.get(m_name, '#fff'), dash='dot')))
                            export_dfs[m_name] = pd.DataFrame({'Date': fc_series.index, f'{m_name}_Price': fc_series.values}).set_index('Date')

                fig_fc.update_layout(template="plotly_dark", height=600, hovermode="x unified")
                st.plotly_chart(fig_fc, use_container_width=True)
                
                # --- Export Options ---
                st.markdown("### 📥 Export Predictions")
                if export_dfs:
                    # Merge all predictions
                    import functools
                    dfs = [df for df in export_dfs.values()]
                    merged_export = functools.reduce(lambda left,right: pd.merge(left,right,on='Date', how='outer'), dfs).round(2)
                    csv = merged_export.to_csv()
                    
                    st.download_button(
                        label="Download Forecast as CSV",
                        data=csv,
                        file_name=f"{selected_company}_forecasts.csv",
                        mime="text/csv",
                    )
