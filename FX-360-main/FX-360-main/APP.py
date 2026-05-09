import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import random

# Page configuration
st.set_page_config(
    page_title="FX-360 | Forex Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional financial look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6B7280;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .positive { color: #10B981; }
    .negative { color: #EF4444; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E3A5F;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Currency pairs data
CURRENCY_PAIRS = {
    'EUR/USD': {'base': 'EUR', 'quote': 'USD', 'pip': 0.0001},
    'GBP/USD': {'base': 'GBP', 'quote': 'USD', 'pip': 0.0001},
    'USD/JPY': {'base': 'USD', 'quote': 'JPY', 'pip': 0.01},
    'USD/CHF': {'base': 'USD', 'quote': 'CHF', 'pip': 0.0001},
    'AUD/USD': {'base': 'AUD', 'quote': 'USD', 'pip': 0.0001},
    'USD/CAD': {'base': 'USD', 'quote': 'CAD', 'pip': 0.0001},
    'NZD/USD': {'base': 'NZD', 'quote': 'USD', 'pip': 0.0001},
    'EUR/GBP': {'base': 'EUR', 'quote': 'GBP', 'pip': 0.0001},
}

# Base prices for simulation
BASE_PRICES = {
    'EUR/USD': 1.0850,
    'GBP/USD': 1.2650,
    'USD/JPY': 149.50,
    'USD/CHF': 0.8750,
    'AUD/USD': 0.6550,
    'USD/CAD': 1.3550,
    'NZD/USD': 0.6150,
    'EUR/GBP': 0.8580,
}

@st.cache_data(ttl=300)
def generate_forex_data(pair: str, days: int = 365) -> pd.DataFrame:
    """Generate realistic forex price data for simulation"""
    np.random.seed(hash(pair) % 2**32)
    
    base_price = BASE_PRICES.get(pair, 1.0)
    pip = CURRENCY_PAIRS[pair]['pip']
    
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    
    # Generate price movement with trend and volatility
    returns = np.random.normal(0, 0.005, days)
    trend = np.sin(np.linspace(0, 4*np.pi, days)) * 0.002
    returns = returns + trend
    
    prices = [base_price]
    for r in returns[1:]:
        prices.append(prices[-1] * (1 + r))
    
    # Generate OHLC data
    data = []
    for i, (date, close) in enumerate(zip(dates, prices)):
        volatility = abs(np.random.normal(0, 0.003))
        high = close * (1 + volatility)
        low = close * (1 - volatility)
        open_price = prices[i-1] if i > 0 else close
        volume = np.random.randint(50000, 200000)
        
        data.append({
            'Date': date,
            'Open': open_price,
            'High': high,
            'Low': low,
            'Close': close,
            'Volume': volume
        })
    
    df = pd.DataFrame(data)
    df.set_index('Date', inplace=True)
    return df

def calculate_sma(data: pd.Series, period: int) -> pd.Series:
    """Calculate Simple Moving Average"""
    return data.rolling(window=period).mean()

def calculate_ema(data: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average"""
    return data.ewm(span=period, adjust=False).mean()

def calculate_rsi(data: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Relative Strength Index"""
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_macd(data: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Calculate MACD"""
    ema_fast = calculate_ema(data, fast)
    ema_slow = calculate_ema(data, slow)
    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_bollinger_bands(data: pd.Series, period: int = 20, std_dev: float = 2):
    """Calculate Bollinger Bands"""
    sma = calculate_sma(data, period)
    std = data.rolling(window=period).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    return upper, sma, lower

def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Average True Range"""
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()

def backtest_ma_crossover(df: pd.DataFrame, fast_period: int, slow_period: int, initial_capital: float = 10000):
    """Backtest Moving Average Crossover Strategy"""
    df = df.copy()
    df['SMA_Fast'] = calculate_sma(df['Close'], fast_period)
    df['SMA_Slow'] = calculate_sma(df['Close'], slow_period)
    
    # Generate signals
    df['Signal'] = 0
    df.loc[df['SMA_Fast'] > df['SMA_Slow'], 'Signal'] = 1
    df.loc[df['SMA_Fast'] < df['SMA_Slow'], 'Signal'] = -1
    
    # Calculate position changes
    df['Position'] = df['Signal'].diff()
    
    # Calculate returns
    df['Returns'] = df['Close'].pct_change()
    df['Strategy_Returns'] = df['Signal'].shift(1) * df['Returns']
    
    # Calculate cumulative returns
    df['Cumulative_Returns'] = (1 + df['Returns']).cumprod()
    df['Strategy_Cumulative'] = (1 + df['Strategy_Returns']).cumprod()
    
    # Calculate portfolio value
    df['Portfolio_Value'] = initial_capital * df['Strategy_Cumulative']
    
    # Calculate metrics
    total_return = (df['Strategy_Cumulative'].iloc[-1] - 1) * 100
    buy_hold_return = (df['Cumulative_Returns'].iloc[-1] - 1) * 100
    
    # Calculate win rate
    trades = df[df['Position'] != 0].copy()
    if len(trades) > 1:
        trades['Trade_Return'] = trades['Close'].pct_change()
        winning_trades = len(trades[trades['Trade_Return'] > 0])
        total_trades = len(trades) - 1
        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0
    else:
        win_rate = 0
        total_trades = 0
    
    # Calculate max drawdown
    rolling_max = df['Strategy_Cumulative'].cummax()
    drawdown = (df['Strategy_Cumulative'] - rolling_max) / rolling_max
    max_drawdown = drawdown.min() * 100
    
    # Sharpe Ratio (annualized)
    sharpe = np.sqrt(252) * df['Strategy_Returns'].mean() / df['Strategy_Returns'].std() if df['Strategy_Returns'].std() != 0 else 0
    
    return df, {
        'total_return': total_return,
        'buy_hold_return': buy_hold_return,
        'win_rate': win_rate,
        'total_trades': total_trades,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe,
        'final_value': df['Portfolio_Value'].iloc[-1]
    }

# Main App
st.markdown('<h1 class="main-header">📊 FX-360</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">360-Degree Forex Analytics & Algorithmic Trading Platform</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/currency-exchange.png", width=80)
    st.markdown("### Navigation")
    
    selected_pair = st.selectbox(
        "Select Currency Pair",
        list(CURRENCY_PAIRS.keys()),
        index=0
    )
    
    time_period = st.selectbox(
        "Time Period",
        ["30 Days", "90 Days", "180 Days", "1 Year", "2 Years"],
        index=3
    )
    
    period_map = {"30 Days": 30, "90 Days": 90, "180 Days": 180, "1 Year": 365, "2 Years": 730}
    days = period_map[time_period]
    
    st.markdown("---")
    st.markdown("### About FX-360")
    st.markdown("""
    FX-360 is a comprehensive Forex analytics platform that provides:
    - Real-time currency analysis
    - Technical indicators
    - Volatility tracking
    - Algorithmic trading simulation
    """)

# Load data
df = generate_forex_data(selected_pair, days)

# Main Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Dashboard", 
    "📊 Technical Analysis", 
    "📉 Volatility", 
    "🤖 Algo Trading", 
    "🔗 Correlation"
])

# Tab 1: Dashboard
with tab1:
    st.markdown("### Currency Pair Overview")
    
    # Key metrics
    current_price = df['Close'].iloc[-1]
    prev_price = df['Close'].iloc[-2]
    change = current_price - prev_price
    change_pct = (change / prev_price) * 100
    high_52w = df['High'].max()
    low_52w = df['Low'].min()
    avg_volume = df['Volume'].mean()
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="Current Price",
            value=f"{current_price:.4f}" if 'JPY' not in selected_pair else f"{current_price:.2f}",
            delta=f"{change_pct:.2f}%"
        )
    
    with col2:
        st.metric(
            label="Daily Change",
            value=f"{change:.4f}" if 'JPY' not in selected_pair else f"{change:.2f}",
            delta=f"{change_pct:.2f}%"
        )
    
    with col3:
        st.metric(
            label="Period High",
            value=f"{high_52w:.4f}" if 'JPY' not in selected_pair else f"{high_52w:.2f}"
        )
    
    with col4:
        st.metric(
            label="Period Low",
            value=f"{low_52w:.4f}" if 'JPY' not in selected_pair else f"{low_52w:.2f}"
        )
    
    with col5:
        st.metric(
            label="Avg Volume",
            value=f"{avg_volume/1000:.1f}K"
        )
    
    st.markdown("---")
    
    # Price Chart
    st.markdown("### Price Chart")
    
    chart_type = st.radio("Chart Type", ["Candlestick", "Line", "OHLC"], horizontal=True)
    
    if chart_type == "Candlestick":
        fig = go.Figure(data=[go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            increasing_line_color='#10B981',
            decreasing_line_color='#EF4444'
        )])
    elif chart_type == "Line":
        fig = go.Figure(data=[go.Scatter(
            x=df.index,
            y=df['Close'],
            mode='lines',
            name='Close',
            line=dict(color='#3B82F6', width=2)
        )])
    else:
        fig = go.Figure(data=[go.Ohlc(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close']
        )])
    
    fig.update_layout(
        title=f"{selected_pair} Price Movement",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white",
        height=500,
        xaxis_rangeslider_visible=False
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Volume Chart
    fig_vol = go.Figure(data=[go.Bar(
        x=df.index,
        y=df['Volume'],
        marker_color='#6366F1'
    )])
    
    fig_vol.update_layout(
        title="Trading Volume",
        xaxis_title="Date",
        yaxis_title="Volume",
        template="plotly_white",
        height=250
    )
    
    st.plotly_chart(fig_vol, use_container_width=True)

# Tab 2: Technical Analysis
with tab2:
    st.markdown("### Technical Indicators")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Moving Averages")
        show_sma = st.checkbox("Show SMA", value=True)
        sma_period = st.slider("SMA Period", 5, 50, 20)
        show_ema = st.checkbox("Show EMA", value=True)
        ema_period = st.slider("EMA Period", 5, 50, 12)
    
    with col2:
        st.markdown("#### Oscillators")
        show_rsi = st.checkbox("Show RSI", value=True)
        rsi_period = st.slider("RSI Period", 7, 21, 14)
        show_macd = st.checkbox("Show MACD", value=True)
        show_bb = st.checkbox("Show Bollinger Bands", value=True)
    
    # Calculate indicators
    df['SMA'] = calculate_sma(df['Close'], sma_period)
    df['EMA'] = calculate_ema(df['Close'], ema_period)
    df['RSI'] = calculate_rsi(df['Close'], rsi_period)
    macd_line, signal_line, histogram = calculate_macd(df['Close'])
    df['MACD'] = macd_line
    df['MACD_Signal'] = signal_line
    df['MACD_Hist'] = histogram
    upper_bb, middle_bb, lower_bb = calculate_bollinger_bands(df['Close'])
    df['BB_Upper'] = upper_bb
    df['BB_Middle'] = middle_bb
    df['BB_Lower'] = lower_bb
    
    st.markdown("---")
    
    # Price with Moving Averages
    fig_ma = go.Figure()
    
    fig_ma.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price',
        increasing_line_color='#10B981',
        decreasing_line_color='#EF4444'
    ))
    
    if show_sma:
        fig_ma.add_trace(go.Scatter(
            x=df.index,
            y=df['SMA'],
            mode='lines',
            name=f'SMA({sma_period})',
            line=dict(color='#F59E0B', width=2)
        ))
    
    if show_ema:
        fig_ma.add_trace(go.Scatter(
            x=df.index,
            y=df['EMA'],
            mode='lines',
            name=f'EMA({ema_period})',
            line=dict(color='#8B5CF6', width=2)
        ))
    
    if show_bb:
        fig_ma.add_trace(go.Scatter(
            x=df.index,
            y=df['BB_Upper'],
            mode='lines',
            name='BB Upper',
            line=dict(color='#94A3B8', width=1, dash='dash')
        ))
        fig_ma.add_trace(go.Scatter(
            x=df.index,
            y=df['BB_Lower'],
            mode='lines',
            name='BB Lower',
            line=dict(color='#94A3B8', width=1, dash='dash'),
            fill='tonexty',
            fillcolor='rgba(148, 163, 184, 0.1)'
        ))
    
    fig_ma.update_layout(
        title=f"{selected_pair} with Technical Indicators",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white",
        height=500,
        xaxis_rangeslider_visible=False
    )
    
    st.plotly_chart(fig_ma, use_container_width=True)
    
    # RSI Chart
    if show_rsi:
        fig_rsi = go.Figure()
        
        fig_rsi.add_trace(go.Scatter(
            x=df.index,
            y=df['RSI'],
            mode='lines',
            name='RSI',
            line=dict(color='#8B5CF6', width=2)
        ))
        
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)")
        
        fig_rsi.update_layout(
            title=f"RSI ({rsi_period})",
            xaxis_title="Date",
            yaxis_title="RSI",
            template="plotly_white",
            height=300,
            yaxis=dict(range=[0, 100])
        )
        
        st.plotly_chart(fig_rsi, use_container_width=True)
    
    # MACD Chart
    if show_macd:
        fig_macd = make_subplots(rows=1, cols=1)
        
        fig_macd.add_trace(go.Scatter(
            x=df.index,
            y=df['MACD'],
            mode='lines',
            name='MACD',
            line=dict(color='#3B82F6', width=2)
        ))
        
        fig_macd.add_trace(go.Scatter(
            x=df.index,
            y=df['MACD_Signal'],
            mode='lines',
            name='Signal',
            line=dict(color='#F59E0B', width=2)
        ))
        
        colors = ['#10B981' if val >= 0 else '#EF4444' for val in df['MACD_Hist']]
        fig_macd.add_trace(go.Bar(
            x=df.index,
            y=df['MACD_Hist'],
            name='Histogram',
            marker_color=colors
        ))
        
        fig_macd.update_layout(
            title="MACD (12, 26, 9)",
            xaxis_title="Date",
            yaxis_title="Value",
            template="plotly_white",
            height=300
        )
        
        st.plotly_chart(fig_macd, use_container_width=True)
    
    # Current Indicator Values
    st.markdown("### Current Indicator Values")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(f"SMA ({sma_period})", f"{df['SMA'].iloc[-1]:.4f}" if 'JPY' not in selected_pair else f"{df['SMA'].iloc[-1]:.2f}")
    
    with col2:
        st.metric(f"EMA ({ema_period})", f"{df['EMA'].iloc[-1]:.4f}" if 'JPY' not in selected_pair else f"{df['EMA'].iloc[-1]:.2f}")
    
    with col3:
        rsi_val = df['RSI'].iloc[-1]
        rsi_status = "Overbought" if rsi_val > 70 else "Oversold" if rsi_val < 30 else "Neutral"
        st.metric(f"RSI ({rsi_period})", f"{rsi_val:.2f}", delta=rsi_status)
    
    with col4:
        macd_val = df['MACD'].iloc[-1]
        signal_val = df['MACD_Signal'].iloc[-1]
        macd_status = "Bullish" if macd_val > signal_val else "Bearish"
        st.metric("MACD Signal", macd_status)

# Tab 3: Volatility
with tab3:
    st.markdown("### Volatility Analysis")
    
    # Calculate volatility metrics
    df['Returns'] = df['Close'].pct_change()
    df['ATR'] = calculate_atr(df['High'], df['Low'], df['Close'])
    df['Volatility_20'] = df['Returns'].rolling(window=20).std() * np.sqrt(252) * 100
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        daily_vol = df['Returns'].std() * 100
        st.metric("Daily Volatility", f"{daily_vol:.2f}%")
    
    with col2:
        annual_vol = df['Returns'].std() * np.sqrt(252) * 100
        st.metric("Annualized Volatility", f"{annual_vol:.2f}%")
    
    with col3:
        current_atr = df['ATR'].iloc[-1]
        st.metric("Current ATR (14)", f"{current_atr:.4f}" if 'JPY' not in selected_pair else f"{current_atr:.2f}")
    
    with col4:
        avg_range = (df['High'] - df['Low']).mean()
        st.metric("Avg Daily Range", f"{avg_range:.4f}" if 'JPY' not in selected_pair else f"{avg_range:.2f}")
    
    st.markdown("---")
    
    # ATR Chart
    fig_atr = go.Figure()
    
    fig_atr.add_trace(go.Scatter(
        x=df.index,
        y=df['ATR'],
        mode='lines',
        name='ATR (14)',
        line=dict(color='#EF4444', width=2),
        fill='tozeroy',
        fillcolor='rgba(239, 68, 68, 0.1)'
    ))
    
    fig_atr.update_layout(
        title="Average True Range (ATR)",
        xaxis_title="Date",
        yaxis_title="ATR",
        template="plotly_white",
        height=350
    )
    
    st.plotly_chart(fig_atr, use_container_width=True)
    
    # Rolling Volatility Chart
    fig_vol = go.Figure()
    
    fig_vol.add_trace(go.Scatter(
        x=df.index,
        y=df['Volatility_20'],
        mode='lines',
        name='20-Day Rolling Volatility',
        line=dict(color='#8B5CF6', width=2),
        fill='tozeroy',
        fillcolor='rgba(139, 92, 246, 0.1)'
    ))
    
    fig_vol.update_layout(
        title="20-Day Rolling Volatility (Annualized)",
        xaxis_title="Date",
        yaxis_title="Volatility (%)",
        template="plotly_white",
        height=350
    )
    
    st.plotly_chart(fig_vol, use_container_width=True)
    
    # Returns Distribution
    st.markdown("### Returns Distribution")
    
    fig_dist = go.Figure()
    
    fig_dist.add_trace(go.Histogram(
        x=df['Returns'].dropna() * 100,
        nbinsx=50,
        marker_color='#3B82F6',
        opacity=0.7
    ))
    
    fig_dist.update_layout(
        title="Distribution of Daily Returns",
        xaxis_title="Daily Return (%)",
        yaxis_title="Frequency",
        template="plotly_white",
        height=350
    )
    
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # Volatility Statistics
    st.markdown("### Volatility Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        stats_data = {
            'Metric': ['Mean Return', 'Std Deviation', 'Skewness', 'Kurtosis', 'Max Daily Gain', 'Max Daily Loss'],
            'Value': [
                f"{df['Returns'].mean() * 100:.4f}%",
                f"{df['Returns'].std() * 100:.4f}%",
                f"{df['Returns'].skew():.4f}",
                f"{df['Returns'].kurtosis():.4f}",
                f"{df['Returns'].max() * 100:.2f}%",
                f"{df['Returns'].min() * 100:.2f}%"
            ]
        }
        st.dataframe(pd.DataFrame(stats_data), hide_index=True, use_container_width=True)
    
    with col2:
        # Value at Risk
        var_95 = df['Returns'].quantile(0.05) * 100
        var_99 = df['Returns'].quantile(0.01) * 100
        
        var_data = {
            'VaR Level': ['95% VaR', '99% VaR'],
            'Daily Loss': [f"{abs(var_95):.2f}%", f"{abs(var_99):.2f}%"],
            'Description': ['5% chance of exceeding this loss', '1% chance of exceeding this loss']
        }
        st.dataframe(pd.DataFrame(var_data), hide_index=True, use_container_width=True)

# Tab 4: Algo Trading
with tab4:
    st.markdown("### Algorithmic Trading Simulator")
    st.markdown("Simulate a Moving Average Crossover strategy and backtest its performance.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        fast_ma = st.slider("Fast MA Period", 5, 50, 10)
    
    with col2:
        slow_ma = st.slider("Slow MA Period", 20, 200, 50)
    
    with col3:
        initial_capital = st.number_input("Initial Capital ($)", 1000, 1000000, 10000, step=1000)
    
    if fast_ma >= slow_ma:
        st.warning("Fast MA period should be less than Slow MA period!")
    else:
        # Run backtest
        backtest_df, metrics = backtest_ma_crossover(df, fast_ma, slow_ma, initial_capital)
        
        st.markdown("---")
        st.markdown("### Strategy Performance")
        
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        
        with col1:
            color = "normal" if metrics['total_return'] >= 0 else "inverse"
            st.metric("Strategy Return", f"{metrics['total_return']:.2f}%")
        
        with col2:
            st.metric("Buy & Hold Return", f"{metrics['buy_hold_return']:.2f}%")
        
        with col3:
            st.metric("Win Rate", f"{metrics['win_rate']:.1f}%")
        
        with col4:
            st.metric("Total Trades", f"{metrics['total_trades']}")
        
        with col5:
            st.metric("Max Drawdown", f"{metrics['max_drawdown']:.2f}%")
        
        with col6:
            st.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
        
        st.markdown("---")
        
        # Strategy Chart
        fig_strategy = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=('Price with MA Signals', 'Portfolio Value'),
            row_heights=[0.6, 0.4]
        )
        
        # Price and MAs
        fig_strategy.add_trace(go.Scatter(
            x=backtest_df.index,
            y=backtest_df['Close'],
            mode='lines',
            name='Close',
            line=dict(color='#64748B', width=1)
        ), row=1, col=1)
        
        fig_strategy.add_trace(go.Scatter(
            x=backtest_df.index,
            y=backtest_df['SMA_Fast'],
            mode='lines',
            name=f'Fast MA ({fast_ma})',
            line=dict(color='#10B981', width=2)
        ), row=1, col=1)
        
        fig_strategy.add_trace(go.Scatter(
            x=backtest_df.index,
            y=backtest_df['SMA_Slow'],
            mode='lines',
            name=f'Slow MA ({slow_ma})',
            line=dict(color='#EF4444', width=2)
        ), row=1, col=1)
        
        # Buy signals
        buy_signals = backtest_df[backtest_df['Position'] == 2]
        fig_strategy.add_trace(go.Scatter(
            x=buy_signals.index,
            y=buy_signals['Close'],
            mode='markers',
            name='Buy Signal',
            marker=dict(symbol='triangle-up', size=12, color='#10B981')
        ), row=1, col=1)
        
        # Sell signals
        sell_signals = backtest_df[backtest_df['Position'] == -2]
        fig_strategy.add_trace(go.Scatter(
            x=sell_signals.index,
            y=sell_signals['Close'],
            mode='markers',
            name='Sell Signal',
            marker=dict(symbol='triangle-down', size=12, color='#EF4444')
        ), row=1, col=1)
        
        # Portfolio Value
        fig_strategy.add_trace(go.Scatter(
            x=backtest_df.index,
            y=backtest_df['Portfolio_Value'],
            mode='lines',
            name='Portfolio Value',
            line=dict(color='#3B82F6', width=2),
            fill='tozeroy',
            fillcolor='rgba(59, 130, 246, 0.1)'
        ), row=2, col=1)
        
        fig_strategy.add_hline(y=initial_capital, line_dash="dash", line_color="gray", row=2, col=1)
        
        fig_strategy.update_layout(
            title=f"MA Crossover Strategy: {fast_ma}/{slow_ma} on {selected_pair}",
            template="plotly_white",
            height=700,
            showlegend=True
        )
        
        fig_strategy.update_yaxes(title_text="Price", row=1, col=1)
        fig_strategy.update_yaxes(title_text="Value ($)", row=2, col=1)
        
        st.plotly_chart(fig_strategy, use_container_width=True)
        
        # Strategy Details
        st.markdown("### Strategy Explanation")
        st.markdown(f"""
        **Moving Average Crossover Strategy:**
        
        - **Buy Signal**: When the {fast_ma}-day MA crosses above the {slow_ma}-day MA (bullish crossover)
        - **Sell Signal**: When the {fast_ma}-day MA crosses below the {slow_ma}-day MA (bearish crossover)
        
        This is a trend-following strategy that aims to capture sustained price movements by entering 
        trades when short-term momentum aligns with longer-term trends.
        
        **Final Portfolio Value: ${metrics['final_value']:,.2f}**
        """)

# Tab 5: Correlation
with tab5:
    st.markdown("### Currency Pair Correlation Analysis")
    st.markdown("Analyze how different currency pairs move in relation to each other.")
    
    # Generate data for all pairs
    all_pairs_data = {}
    for pair in CURRENCY_PAIRS.keys():
        pair_df = generate_forex_data(pair, days)
        all_pairs_data[pair] = pair_df['Close'].pct_change()
    
    # Create correlation matrix
    correlation_df = pd.DataFrame(all_pairs_data)
    correlation_matrix = correlation_df.corr()
    
    # Heatmap
    fig_corr = go.Figure(data=go.Heatmap(
        z=correlation_matrix.values,
        x=correlation_matrix.columns,
        y=correlation_matrix.index,
        colorscale='RdBu_r',
        zmid=0,
        text=np.round(correlation_matrix.values, 2),
        texttemplate='%{text}',
        textfont={"size": 12},
        hoverongaps=False
    ))
    
    fig_corr.update_layout(
        title="Currency Pair Correlation Matrix",
        template="plotly_white",
        height=600,
        xaxis_title="Currency Pair",
        yaxis_title="Currency Pair"
    )
    
    st.plotly_chart(fig_corr, use_container_width=True)
    
    st.markdown("---")
    
    # Pair comparison
    st.markdown("### Compare Two Pairs")
    
    col1, col2 = st.columns(2)
    
    with col1:
        pair1 = st.selectbox("First Pair", list(CURRENCY_PAIRS.keys()), index=0, key="pair1")
    
    with col2:
        pair2 = st.selectbox("Second Pair", list(CURRENCY_PAIRS.keys()), index=1, key="pair2")
    
    if pair1 != pair2:
        df1 = generate_forex_data(pair1, days)
        df2 = generate_forex_data(pair2, days)
        
        # Normalize prices for comparison
        df1_norm = df1['Close'] / df1['Close'].iloc[0] * 100
        df2_norm = df2['Close'] / df2['Close'].iloc[0] * 100
        
        fig_compare = go.Figure()
        
        fig_compare.add_trace(go.Scatter(
            x=df1.index,
            y=df1_norm,
            mode='lines',
            name=pair1,
            line=dict(color='#3B82F6', width=2)
        ))
        
        fig_compare.add_trace(go.Scatter(
            x=df2.index,
            y=df2_norm,
            mode='lines',
            name=pair2,
            line=dict(color='#EF4444', width=2)
        ))
        
        fig_compare.update_layout(
            title=f"Normalized Price Comparison: {pair1} vs {pair2}",
            xaxis_title="Date",
            yaxis_title="Normalized Price (Base = 100)",
            template="plotly_white",
            height=400
        )
        
        st.plotly_chart(fig_compare, use_container_width=True)
        
        # Calculate correlation
        corr = correlation_matrix.loc[pair1, pair2]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Correlation Coefficient", f"{corr:.4f}")
        
        with col2:
            if corr > 0.7:
                relationship = "Strong Positive"
            elif corr > 0.3:
                relationship = "Moderate Positive"
            elif corr > -0.3:
                relationship = "Weak/None"
            elif corr > -0.7:
                relationship = "Moderate Negative"
            else:
                relationship = "Strong Negative"
            st.metric("Relationship", relationship)
        
        with col3:
            interpretation = "Move together" if corr > 0.3 else "Move opposite" if corr < -0.3 else "Independent"
            st.metric("Trading Implication", interpretation)
    else:
        st.info("Please select two different currency pairs to compare.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6B7280; padding: 1rem;">
    <p>FX-360 | Forex Analytics Platform</p>
    <p style="font-size: 0.8rem;">Data is simulated for demonstration purposes. Not financial advice.</p>
</div>
""", unsafe_allow_html=True)