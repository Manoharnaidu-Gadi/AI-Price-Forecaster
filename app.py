import streamlit as st
import yfinance as yf
from prophet import Prophet
import plotly.graph_objects as go
from datetime import date

# 1. Setup the Web Page Title
st.set_page_config(page_title="AI Price Forecaster", layout="wide")
st.title("📈 AI Price Forecasting Dashboard")
st.write("Predict future prices using Machine Learning.")

# 2. Sidebar for User Inputs
st.sidebar.header("Configuration")
# User types a stock ticker (e.g., AAPL for Apple, BTC-USD for Bitcoin)
ticker = st.sidebar.text_input("Enter Ticker Symbol", value="AAPL").upper()
# User selects how many years of history to train the AI on
years_history = st.sidebar.slider("Years of historical data for training:", 1, 5, 3)
# User selects how many days into the future to predict
period = st.sidebar.slider("Days to predict into the future:", 30, 365, 90)

# Calculate dates
START = date(date.today().year - years_history, date.today().month, date.today().day).strftime("%Y-%m-%d")
TODAY = date.today().strftime("%Y-%m-%d")

# 3. Load Data from Yahoo Finance
@st.cache_data # This keeps the app fast by caching the data
def load_data(symbol):
    data = yf.download(symbol, START, TODAY)
    data.reset_index(inplace=True)
    return data

data_load_state = st.text("Fetching data from Yahoo Finance...")
try:
    df = load_data(ticker)
    data_load_state.text("Data loaded successfully!")
    
    # Show raw data table if requested
    if st.checkbox("Show raw historical data"):
        st.subheader("Raw Data")
        st.write(df.tail())

    # 4. Interactive Historical Chart
    st.subheader("Historical Price Chart")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'].squeeze(), name="Close Price", line=dict(color='#00b4d8')))
    fig.layout.update(xaxis_rangeslider_visible=True, template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    # 5. The AI Forecasting (Prophet)
    st.subheader("🔮 AI Future Forecast")
    with st.spinner("AI is analyzing trends and generating predictions..."):
        # Prophet requires specific column names: 'ds' for date and 'y' for value
        df_train = df[['Date', 'Close']].copy()
        df_train.columns = ['ds', 'y']
        df_train['ds'] = df_train['ds'].dt.tz_localize(None) # Remove timezone for Prophet

        # Initialize and train the AI model
        model = Prophet()
        model.fit(df_train)
        
        # Make a future timeline and predict
        future = model.make_future_dataframe(periods=period)
        forecast = model.predict(future)

        # 6. Display Forecast Chart
        fig_forecast = go.Figure()
        # Historical actual prices
        fig_forecast.add_trace(go.Scatter(x=df_train['ds'], y=df_train['y'], name="Actual Price", line=dict(color='#00b4d8')))
        # Predicted future prices
        fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name="Predicted Price", line=dict(color='#ffb703', dash='dash')))
        fig_forecast.layout.update(template="plotly_dark", title_text="Actual vs Predicted Prices")
        st.plotly_chart(fig_forecast, use_container_width=True)
        
        # Show exact predicted numbers for the final day
        last_predict = forecast.iloc[-1]
        st.metric(label=f"Predicted Price on {last_predict['ds'].strftime('%Y-%m-%d')}", value=f"${last_predict['yhat']:.2f}")

except Exception as e:
    data_load_state.text(f"Error: Could not find ticker symbol '{ticker}'. Please try a standard symbol like AAPL, TSLA, or BTC-USD.")