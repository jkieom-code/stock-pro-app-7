import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression

# --- Configuration ---
st.set_page_config(
    page_title="ProStock | Professional Stock Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Professional UI (Light Mode) ---
st.markdown("""
    <style>
    /* Main App Background */
    .stApp {
        background-color: #FFFFFF;
        color: #000000;
    }
    
    /* Metric Cards */
    .metric-card {
        background-color: #F0F2F6;
        border: 1px solid #D1D5DB;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #000000;
    }
    
    /* Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        font-weight: bold;
        background-color: #000000; 
        color: #FFFFFF;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #F8F9FA;
        border-right: 1px solid #E5E7EB;
    }
    
    /* Analysis Box */
    .ai-analysis {
        background-color: #e8f4f8;
        border-left: 5px solid #0066cc;
        padding: 15px;
        border-radius: 5px;
        margin-top: 20px;
        color: #0f172a;
    }

    /* Hide Streamlit default menu */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.title("📈 ProStock Analysis")
if st.sidebar.button("🔄 Refresh Data"):
    st.rerun()

st.sidebar.markdown("---")

ticker = st.sidebar.text_input("Enter Stock Ticker", value="AAPL").upper()

# Timeframe Selection for "Live" feel
timeframe = st.sidebar.selectbox(
    "Chart Timeframe",
    ["1 Minute", "5 Minute", "1 Hour", "1 Day"],
    index=0
)

# Map UI selection to yfinance interval/period
if timeframe == "1 Minute":
    interval = "1m"
    period = "1d" # 1m data is best viewed over 1 day
elif timeframe == "5 Minute":
    interval = "5m"
    period = "5d"
elif timeframe == "1 Hour":
    interval = "1h"
    period = "1mo"
else:
    interval = "1d"
    period = "1y" # Default daily view

# Only show Date Input if we are in Daily mode (History mode)
if interval == "1d":
    start_date = st.sidebar.date_input("Start Date", value=datetime.now() - timedelta(days=365))
    end_date = st.sidebar.date_input("End Date", value=datetime.now())
else:
    st.sidebar.caption(f"⚡ Live Mode: Showing last {period} of {interval} data.")

st.sidebar.subheader("Technical Indicators")
show_sma = st.sidebar.checkbox("SMA (Simple Moving Average)", value=True)
sma_period = st.sidebar.number_input("SMA Period", value=20)
show_ema = st.sidebar.checkbox("EMA (Exp. Moving Average)")
ema_period = st.sidebar.number_input("EMA Period", value=50)
show_bb = st.sidebar.checkbox("Bollinger Bands")
show_rsi = st.sidebar.checkbox("RSI (Relative Strength Index)")

# --- Helper Functions ---
@st.cache_data(ttl=60) # Cache data for 60 seconds to allow for "fresh" data on reload
def get_stock_data(ticker, interval, period, start=None, end=None):
    try:
        if interval == "1d" and start and end:
            data = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
        else:
            # For intraday (1m, 5m), we must use 'period' parameter
            data = yf.download(ticker, period=period, interval=interval, progress=False)
        return data
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None

@st.cache_data(ttl=300)
def get_stock_info(ticker):
    try:
        stock = yf.Ticker(ticker)
        return stock.info, stock.news
    except Exception as e:
        return None, None

def calculate_rsi(data, window=14):
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def generate_ai_commentary(ticker, current_price, sma, rsi, pct_change):
    """Generates a rule-based AI analysis of the stock."""
    commentary = f"**AI Analyst Report for {ticker}:**\n\n"
    
    # Trend Analysis
    if current_price > sma:
        commentary += f"🟢 **Trend:** The stock is currently trading **above** its {sma_period}-period SMA (${sma:.2f}), indicating a **Bullish** trend.\n\n"
    else:
        commentary += f"🔴 **Trend:** The stock is trading **below** its {sma_period}-period SMA (${sma:.2f}), suggesting a **Bearish** trend.\n\n"

    # Momentum Analysis (RSI)
    if rsi > 70:
        commentary += f"⚠️ **Momentum:** The RSI is at **{rsi:.2f}**, which is considered **Overbought**. Traders might expect a pullback.\n\n"
    elif rsi < 30:
        commentary += f"✅ **Momentum:** The RSI is at **{rsi:.2f}**, which is considered **Oversold**. This often signals a potential reversal.\n\n"
    else:
        commentary += f"🔵 **Momentum:** The RSI is **Neutral** at {rsi:.2f}.\n\n"
    
    # Recent Performance
    if pct_change > 0:
        commentary += f"📈 **Performance:** The stock is up **{pct_change:.2f}%** in this timeframe."
    else:
        commentary += f"📉 **Performance:** The stock is down **{pct_change:.2f}%** in this timeframe."
        
    return commentary

# --- Main App Logic ---

# Fetch Data
if ticker:
    # Handle optional date args for Daily mode
    s_date = start_date if interval == "1d" else None
    e_date = end_date if interval == "1d" else None
    
    data = get_stock_data(ticker, interval, period, s_date, e_date)
    info, news = get_stock_info(ticker)

    if data is not None and len(data) > 0:
        # Clean data structure (Handle MultiIndex from yfinance)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Calculate Indicators
        data['SMA'] = data['Close'].rolling(window=sma_period).mean()
        data['EMA'] = data['Close'].ewm(span=ema_period, adjust=False).mean()
        data['RSI'] = calculate_rsi(data)
        
        # Bollinger Bands
        data['BB_Middle'] = data['Close'].rolling(window=20).mean()
        data['BB_Upper'] = data['BB_Middle'] + 2 * data['Close'].rolling(window=20).std()
        data['BB_Lower'] = data['BB_Middle'] - 2 * data['Close'].rolling(window=20).std()

        # --- Dashboard Header ---
        col1, col2, col3, col4 = st.columns(4)
        
        current_price = data['Close'].iloc[-1]
        
        # Ensure we have at least 2 rows for change calculation
        if len(data) > 1:
            prev_close = data['Close'].iloc[-2]
            price_change = current_price - prev_close
            pct_change = (price_change / prev_close) * 100
        else:
            price_change = 0
            pct_change = 0
        
        # Safely access dictionary keys with defaults
        market_cap = info.get('marketCap', 'N/A')
        volume = info.get('volume', 'N/A')
        pe_ratio = info.get('trailingPE', 'N/A')

        # Custom Metric Card Styling
        with col1:
            st.metric(label=f"Price ({interval})", value=f"${current_price:.2f}", delta=f"{price_change:.2f} ({pct_change:.2f}%)")
        with col2:
            st.metric(label="Market Cap", value=f"{market_cap:,.0f}" if isinstance(market_cap, (int, float)) else market_cap)
        with col3:
            st.metric(label="Volume", value=f"{volume:,.0f}" if isinstance(volume, (int, float)) else volume)
        with col4:
            st.metric(label="P/E Ratio", value=f"{pe_ratio}")

        # --- Tabs ---
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Chart", "🤖 AI Analyst", "📰 News", "📋 Info"])

        # Tab 1: Interactive Charts
        with tab1:
            st.subheader(f"{ticker} {interval} Chart")
            
            fig = go.Figure()

            # Clean Candlestick Trace
            fig.add_trace(go.Candlestick(
                x=data.index,
                open=data['Open'],
                high=data['High'],
                low=data['Low'],
                close=data['Close'],
                name='Price',
                increasing_line_color='#26A69A', # Standard TradingView Green
                decreasing_line_color='#EF5350'  # Standard TradingView Red
            ))

            # Overlays (Optional)
            if show_sma:
                fig.add_trace(go.Scatter(x=data.index, y=data['SMA'], line=dict(color='#FFA500', width=1), name=f'SMA {sma_period}'))
            if show_ema:
                fig.add_trace(go.Scatter(x=data.index, y=data['EMA'], line=dict(color='#00CED1', width=1), name=f'EMA {ema_period}'))
            if show_bb:
                fig.add_trace(go.Scatter(x=data.index, y=data['BB_Upper'], line=dict(color='#808080', width=1, dash='dash'), name='Upper BB'))
                fig.add_trace(go.Scatter(x=data.index, y=data['BB_Lower'], line=dict(color='#808080', width=1, dash='dash'), name='Lower BB'))

            # Professional Layout
            fig.update_layout(
                height=600, 
                template="plotly_white", 
                title_text="", 
                xaxis_rangeslider_visible=False, # Hides the bottom slider for cleaner look
                yaxis_title="Price (USD)",
                xaxis_title="Time"
            )
            st.plotly_chart(fig, use_container_width=True)

            if show_rsi:
                st.subheader("Relative Strength Index (RSI)")
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(x=data.index, y=data['RSI'], name='RSI', line=dict(color='#7E57C2')))
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="#EF5350") # Red
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="#26A69A") # Green
                fig_rsi.update_layout(height=300, template="plotly_white", yaxis_title="RSI", xaxis_title="Time")
                st.plotly_chart(fig_rsi, use_container_width=True)

        # Tab 2: AI Analyst & Prediction
        with tab2:
            st.subheader("🤖 Smart AI Analysis")
            
            # Generate AI Commentary
            if len(data) > sma_period:
                latest_sma = data['SMA'].iloc[-1]
                latest_rsi = data['RSI'].iloc[-1]
                ai_report = generate_ai_commentary(ticker, current_price, latest_sma, latest_rsi, pct_change)
                
                st.markdown(f"""
                <div class="ai-analysis">
                    {ai_report.replace(chr(10), '<br>')}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("Not enough data points to generate full AI analysis. Try a larger timeframe.")

            st.markdown("---")
            st.subheader("📊 Price Prediction Model (Linear Regression)")
            st.info(f"Projection based on the last {len(data)} {interval} candles.")

            # Prepare data for ML
            data_ml = data[['Close']].copy()
            data_ml = data_ml.dropna()
            
            if len(data_ml) > 10:
                data_ml['Numbers'] = list(range(0, len(data_ml)))
                
                X = np.array(data_ml[['Numbers']])
                y = data_ml['Close'].values
                
                model = LinearRegression().fit(X, y)
                
                # Predict next 30 units (minutes or days depending on interval)
                last_index = data_ml['Numbers'].iloc[-1]
                future_X = np.array([list(range(last_index + 1, last_index + 31))]).reshape(-1, 1)
                future_pred = model.predict(future_X)
                
                # Plotting Prediction
                fig_pred = go.Figure()
                fig_pred.add_trace(go.Scatter(x=data_ml.index, y=data_ml['Close'], name='Historical Price', line=dict(color='blue')))
                
                # Create future x-axis (approximate)
                last_time = data_ml.index[-1]
                if interval == '1m':
                    future_dates = [last_time + timedelta(minutes=x) for x in range(1, 31)]
                elif interval == '1d':
                    future_dates = [last_time + timedelta(days=x) for x in range(1, 31)]
                else:
                    future_dates = [last_time + timedelta(hours=x) for x in range(1, 31)] # Approx fallback
                
                fig_pred.add_trace(go.Scatter(x=future_dates, y=future_pred, name='Predicted Trend', line=dict(color='red', dash='dot')))
                fig_pred.update_layout(template="plotly_white", title="Trend Forecast")
                st.plotly_chart(fig_pred, use_container_width=True)
            else:
                st.warning("Not enough data to run prediction model.")

        # Tab 3: News
        with tab3:
            st.subheader(f"Latest News for {ticker}")
            
            if news:
                count = 0
                for item in news:
                    if count >= 10: break
                    
                    title = item.get('title')
                    if not title and 'content' in item:
                        title = item['content'].get('title')
                    if not title:
                        continue 
                        
                    link = item.get('link')
                    if not link:
                        link = item.get('url')
                    if not link and 'clickThroughUrl' in item:
                        if isinstance(item['clickThroughUrl'], dict):
                            link = item['clickThroughUrl'].get('url')
                    if not link and 'content' in item:
                        link = item['content'].get('clickThroughUrl', {}).get('url')
                    
                    if not link:
                        link = f"https://finance.yahoo.com/quote/{ticker}/news"
                    
                    publisher = item.get('publisher', 'Yahoo Finance')
                    
                    try:
                        publish_time = item.get('providerPublishTime')
                        if publish_time:
                            time_str = datetime.fromtimestamp(publish_time).strftime('%Y-%m-%d %H:%M')
                        else:
                            time_str = "Recent"
                    except:
                        time_str = "Recent"

                    st.markdown(f"""
                    <div style='background-color: #F0F2F6; padding: 15px; border-radius: 10px; margin-bottom: 10px; border: 1px solid #E5E7EB;'>
                        <a href="{link}" target="_blank" style="text-decoration: none; color: #0066CC; font-size: 18px; font-weight: bold;">
                            {title}
                        </a>
                        <p style='color: #333333; font-size: 14px; margin-top: 5px;'>
                            Publisher: {publisher} | {time_str}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    count += 1
            else:
                st.warning("No specific news articles found.")
                st.markdown(f"[Search Yahoo Finance](https://finance.yahoo.com/quote/{ticker}/news)")

        # Tab 4: Fundamentals
        with tab4:
            st.subheader("Company Fundamentals")
            
            f_col1, f_col2 = st.columns(2)
            
            with f_col1:
                st.write(f"**Sector:** {info.get('sector', 'N/A')}")
                st.write(f"**Industry:** {info.get('industry', 'N/A')}")
                st.write(f"**Country:** {info.get('country', 'N/A')}")
            
            with f_col2:
                st.write(f"**Employees:** {info.get('fullTimeEmployees', 'N/A')}")
                st.write(f"**Website:** {info.get('website', 'N/A')}")
            
            st.markdown("### Business Summary")
            st.write(info.get('longBusinessSummary', 'N/A'))

    else:
        st.error("Invalid Ticker or No Data Found. Please check the stock symbol.")

else:
    st.info("Please enter a stock ticker in the sidebar to begin analysis.")
