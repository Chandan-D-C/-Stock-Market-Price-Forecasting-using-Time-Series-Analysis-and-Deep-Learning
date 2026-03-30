# ⚡ Stock Market Price Forecasting using Time Series Analysis

_Predicting stock price movements utilizing Time Series Analysis and Deep Learning models to empower better financial decisions._

---

## 📌 Table of Contents
- <a href="#overview">Overview</a>
- <a href="#business-problem">Business Problem</a>
- <a href="#dataset">Dataset</a>
- <a href="#tools--technologies">Tools & Technologies</a>
- <a href="#project-structure">Project Structure</a>
- <a href="#data-cleaning--preparation">Data Cleaning & Preparation</a>
- <a href="#exploratory-data-analysis-eda">Exploratory Data Analysis (EDA)</a>
- <a href="#research-questions--key-findings">Research Questions & Key Findings</a>
- <a href="#dashboard">Dashboard</a>
- <a href="#how-to-run-this-project">How to Run This Project</a>
- <a href="#final-recommendations">Final Recommendations</a>
- <a href="#author--contact">Author & Contact</a>

---
<h2><a class="anchor" id="overview"></a>Overview</h2>

VoltVision Forecast is an advanced interactive platform designed to seamlessly analyze historical stock data and predict future price movements. Through a premium, fintech-style dark mode dashboard, it provides powerful tools for Exploratory Data Analysis (EDA), time series decomposition, and evaluates multiple state-of-the-art statistical and deep learning models side-by-side.

---
<h2><a class="anchor" id="business-problem"></a>Business Problem</h2>

Predicting stock market prices is a highly complex task due to extreme volatility, noise, and non-linear dynamic shifts in financial markets. This project aims to:
- Provide robust tools to visualize historical trends
- Output reliable future forecasts to aid informed financial decisions
- Compare traditional statistical models against modern deep learning architectures
- Evaluate model accuracy to understand varying stock dynamics

---
<h2><a class="anchor" id="dataset"></a>Dataset</h2>

- **Default Data**: `all_stocks_5yr.csv` (Historical performance of prominent stocks)
- **Features Analyzed**: Open, High, Low, Close, and Volume metrics
- **Extensibility**: Robustly supports custom uploaded CSV datasets containing date and price columns

---
<h2><a class="anchor" id="tools--technologies"></a>Tools & Technologies</h2>

- **Frontend & UI**: Streamlit
- **Data Manipulation**: Python (Pandas, NumPy)
- **Visualizations**: Plotly (Interactive Candlestick, Line, Bar, and Scatter plots)
- **Statistical Modeling**: Statsmodels (ARIMA, SARIMA, Seasonal Decomposition)
- **Advanced Forecasting**: Prophet (by Meta)
- **Deep Learning**: TensorFlow & Keras (LSTM)
- **Evaluation**: Scikit-learn (RMSE, MAE, MSE metrics)

---
<h2><a class="anchor" id="project-structure"></a>Project Structure</h2>

```
TimeSeriesAnalysis/
│
├── README.md
├── app.py                      # Main Streamlit Dashboard Application
├── all_stocks_5yr.csv          # Default Historical Dataset
```

---
<h2><a class="anchor" id="data-cleaning--preparation"></a>Data Cleaning & Preparation</h2>

- **Data Ingestion**: `@st.cache_data` is used for high-performance reading and caching.
- **Filtering Pipeline**: Interactive filtering of time series by selected Company Ticker and custom Date Ranges.
- **Normalization**: LSTM sequences are standardized using `MinMaxScaler` for deep learning convergence.
- **Time Steps**: Time series slicing uses a rolling window of 60 days to predict consecutive price behavior.

---
<h2><a class="anchor" id="exploratory-data-analysis-eda"></a>Exploratory Data Analysis (EDA)</h2>

**Historical Movements:**
- Visualized interactive candlestick patterns against market volumes to identify buying/selling pressure.
- Tracked macro daily trends with smoothed percent-change metrics.

**Seasonal Decomposition:**
- Extracted underlying patterns by separating the closing price signal into Trend, Seasonality, and Residual components (Multiplicative logic with an annual 252-day period).

---
<h2><a class="anchor" id="research-questions--key-findings"></a>Research Questions & Key Findings</h2>

1. **How do models compare?** Traditional statistical models like ARIMA/SARIMA excel at linear, predictable patterns. Prophet leverages strong seasonal properties effectively, while LSTM adapts rapidly to volatile, non-linear sequences.
2. **Model Evaluation:** Analyzed models side-by-side highlighting the lowest Root Mean Squared Error (RMSE) to pinpoint outperformance.
3. **Volatility Insights:** Residual graphs from decomposition indicate periods of high market uncertainty, mapping directly to larger model error bands.

---
<h2><a class="anchor" id="dashboard"></a>Dashboard</h2>
<img width="1906" height="1050" alt="Screenshot 2026-03-30 201235" src="https://github.com/user-attachments/assets/aa7ca926-58f3-40c7-adc2-e7d91d01d96e" />
<img width="1905" height="1037" alt="Screenshot 2026-03-30 201603" src="https://github.com/user-attachments/assets/37194065-fa5a-48fa-81bd-2da96c5ac0af" />


- Real-time model training progress
- Side-by-side multi-model RMSE/MSE assessment
- Interactive future forecast overlay charts detailing Prophet Confidence Intervals and predicted lines
- Single-click CSV export for aggregated multi-model predictions

---
<h2><a class="anchor" id="how-to-run-this-project"></a>How to Run This Project</h2>

1. Clone the repository:
```bash
git clone https://github.com/yourusername/VoltVision-Forecast.git
cd VoltVision-Forecast
```
2. Install the required dependencies:
```bash
pip install streamlit pandas numpy plotly statsmodels scikit-learn prophet tensorflow
```
3. Run the application:
```bash
python -m streamlit run app.py
```
4. Access the App: Open your browser to `http://localhost:8501`.

---
<h2><a class="anchor" id="final-recommendations"></a>Final Recommendations</h2>

- Expand the deep learning pipeline to include Gated Recurrent Units (GRUs) for performance benchmarking against LSTM.
- Implement real-time data feeding via APIs (like AlphaVantage or yfinance) instead of static CSV files.
- Introduce advanced sentiment analysis overlay to further refine price prediction error bounds.

---
<h2><a class="anchor" id="author--contact"></a>Author & Contact</h2>

- **Author:** [Chandan]
- **Contact:** [chandan20041220@gmail.com]
- **GitHub:** [https://github.com/Chandan-D-C]
