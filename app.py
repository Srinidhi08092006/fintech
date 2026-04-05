import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import numpy as np
from sklearn.linear_model import LinearRegression

# --- PAGE CONFIG ---
st.set_page_config(page_title="Intelligent Expense Dashboard", page_icon="💰", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
    div.stButton > button:first-child {
        background-color: #007bff;
        color: white;
        border-radius: 5px;
    }
    .sentiment-happy { color: #28a745; font-weight: bold; }
    .sentiment-sad { color: #dc3545; font-weight: bold; }
    .sentiment-neutral { color: #6c757d; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# --- FILE PATH ---
FILE_PATH = "expenses.csv"

# --- CATEGORIES ---
CATEGORIES = ['Food', 'Transport', 'Shopping', 'Bills', 'Others']

# --- SENTIMENT ENGINE ---
def analyze_sentiment(category, description):
    desc = str(description).lower()
    
    # Keyword based priority
    happy_keywords = ['gift', 'movie', 'hobby', 'decor', 'gym', 'friend', 'snack', 'restaurant', 'coffee', 'treat', 'party']
    sad_keywords = ['bill', 'tax', 'fine', 'medical', 'rent', 'insurance', 'water', 'electricity', 'debt', 'repair']
    
    if any(k in desc for k in happy_keywords):
        return 'Happy 😊'
    if any(k in desc for k in sad_keywords):
        return 'Sad 😔'
    
    # Category defaults
    if category in ['Shopping', 'Others']:
        return 'Happy 😊'
    if category in ['Bills']:
        return 'Sad 😔'
    
    return 'Neutral 😐'

# --- DATA LOADING & SAVING ---
@st.cache_data(ttl=60)
def load_data():
    if os.path.exists(FILE_PATH):
        df = pd.read_csv(FILE_PATH)
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.dropna(subset=['Date'])
        
        # Backward compatibility for Sentiment column
        if 'Sentiment' not in df.columns:
            df['Sentiment'] = df.apply(lambda x: analyze_sentiment(x['Category'], x['Description']), axis=1)
            save_data(df) # Update file to include sentiments
        return df
    else:
        return pd.DataFrame(columns=['Date', 'Category', 'Amount', 'Description', 'Sentiment'])

def save_data(df):
    df.to_csv(FILE_PATH, index=False, date_format='%Y-%m-%d')

# --- HELPERS ---
def get_monthly_summary(df):
    current_month = datetime.now().month
    current_year = datetime.now().year
    monthly_df = df[(df['Date'].dt.month == current_month) & (df['Date'].dt.year == current_year)]
    return monthly_df

def predict_next_month(df):
    monthly_stats = df.copy()
    monthly_stats['MonthYear'] = monthly_stats['Date'].dt.to_period('M')
    stats = monthly_stats.groupby('MonthYear')['Amount'].sum().reset_index()
    if len(stats) < 2: return None
    stats['MonthOrdinal'] = range(len(stats))
    model = LinearRegression().fit(stats[['MonthOrdinal']], stats['Amount'])
    prediction = model.predict(np.array([[len(stats)]]))[0]
    return max(0, round(prediction, 2))

# --- MAIN APP ---
def main():
    st.title("💰 Intelligent Expense Management Dashboard")
    st.caption("Now with Sentiment Analysis & Happiness Quotient 🧠")
    st.markdown("---")

    df = load_data()

    # --- SIDEBAR ---
    st.sidebar.header("⚙️ Dashboard Controls")
    budget = st.sidebar.number_input("Set Monthly Budget ($)", min_value=0.0, value=2000.0, step=100.0)
    filter_category = st.sidebar.multiselect("Filter by Category", options=CATEGORIES, default=CATEGORIES)
    filter_sentiment = st.sidebar.multiselect("Filter by Sentiment", options=['Happy 😊', 'Sad 😔', 'Neutral 😐'], default=['Happy 😊', 'Sad 😔', 'Neutral 😐'])
    
    filtered_df = df[(df['Category'].isin(filter_category)) & (df['Sentiment'].isin(filter_sentiment))]

    # --- TOP METRICS ---
    monthly_df = get_monthly_summary(df)
    total_monthly = monthly_df['Amount'].sum()
    
    # Calculate Happiness Index
    if not monthly_df.empty:
        happy_count = len(monthly_df[monthly_df['Sentiment'] == 'Happy 😊'])
        happiness_index = (happy_count / len(monthly_df)) * 100
    else:
        happiness_index = 0
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Monthly Spending", f"${total_monthly:,.2f}")
    with col2:
        remaining = budget - total_monthly
        st.metric("Remaining Budget", f"${remaining:,.2f}", delta=f"{remaining:,.2f}")
    with col3:
        st.metric("Happiness Index", f"{happiness_index:.1f}%", help="Percentage of 'Happy' expenses this month")
    with col4:
        if not monthly_df.empty:
            highest_cat = monthly_df.groupby('Category')['Amount'].sum().idxmax()
            st.metric("Main Money Drainer", highest_cat)
        else: st.metric("Main Money Drainer", "N/A")
    with col5:
        prediction = predict_next_month(df)
        st.metric("Next Month Forecast", f"${prediction:,.2f}" if prediction else "N/A")

    # --- BUDGET WARNINGS ---
    if total_monthly > budget:
        st.error(f"🚨 **Over Budget!** You are **${total_monthly - budget:,.2f}** over the limit.")
    elif total_monthly > budget * 0.8:
        st.warning(f"⚠️ **Budget limit approaching:** Used **{ (total_monthly/budget)*100:.1f}%**")

    # --- CHARTS SECTION ---
    st.markdown("### 📊 Emotional & Financial Analytics")
    c1, c2, c3 = st.columns([2, 1, 1])
    
    with c1:
        # Category Summary
        cat_summary = filtered_df.groupby('Category')['Amount'].sum().reset_index()
        fig_bar = px.bar(cat_summary, x='Category', y='Amount', title='Spending by Category', 
                         color='Category', color_discrete_sequence=px.colors.qualitative.Prism)
        st.plotly_chart(fig_bar, use_container_width=True)
        
    with c2:
        # Sentiment Distribution
        sent_summary = filtered_df.groupby('Sentiment').size().reset_index(name='Count')
        fig_sent = px.pie(sent_summary, values='Count', names='Sentiment', title='Emotional Distribution',
                          color='Sentiment', color_discrete_map={'Happy 😊': '#28a745', 'Sad 😔': '#dc3545', 'Neutral 😐': '#6c757d'},
                          hole=0.4)
        st.plotly_chart(fig_sent, use_container_width=True)
        
    with c3:
        # Distribution by Amount
        fig_pie = px.pie(cat_summary, values='Amount', names='Category', title='Financial Footprint')
        st.plotly_chart(fig_pie, use_container_width=True)

    # Monthly Trend
    trend_df = df.copy()
    trend_df['Month'] = trend_df['Date'].dt.strftime('%b %Y')
    monthly_trend = trend_df.groupby('Month')['Amount'].sum().reset_index()
    monthly_trend['MonthSort'] = pd.to_datetime(monthly_trend['Month'], format='%b %Y')
    monthly_trend = monthly_trend.sort_values('MonthSort')
    
    fig_line = px.line(monthly_trend, x='Month', y='Amount', title='Spending Over Time', 
                       markers=True, line_shape='spline', text=monthly_trend['Amount'].apply(lambda x: f"${x:,.0f}"))
    st.plotly_chart(fig_line, use_container_width=True)

    # --- INSIGHTS ---
    st.markdown("### 🔍 Intelligent Insights")
    i1, i2 = st.columns(2)
    with i1:
        if not df.empty:
            anomalies = []
            for cat in CATEGORIES:
                cat_df = df[df['Category'] == cat]
                if len(cat_df) >= 3:
                    mean, std = cat_df['Amount'].mean(), cat_df['Amount'].std()
                    high_exp = cat_df[cat_df['Amount'] > mean + (2 * std)]
                    for _, row in high_exp.iterrows(): anomalies.append(row)
            if anomalies:
                st.info("💡 **Anomalous Spending:** Found high spikes in your history.")
                st.dataframe(pd.DataFrame(anomalies)[['Date', 'Category', 'Amount', 'Description']], use_container_width=True)
            else: st.success("✅ No unusual spending patterns detected.")
    
    with i2:
        if happiness_index > 70: st.success("🌟 Your spending is mostly contributing to your happiness!")
        elif happiness_index < 40: st.warning("😔 A lot of your spending is on 'Sad' necessities. Try allocating more for joy!")
        else: st.info("🤔 Your emotional spending balance is stable.")

    # --- ADD EXPENSE FORM ---
    st.markdown("---")
    col_form, col_hist = st.columns([1, 2])
    
    with col_form:
        st.markdown("### 📝 New Expense")
        with st.form("expense_form", clear_on_submit=True):
            new_date = st.date_input("Date", value=datetime.now())
            new_cat = st.selectbox("Category", options=CATEGORIES)
            new_amount = st.number_input("Amount ($)", min_value=0.0, step=1.0)
            new_desc = st.text_input("What was this for?")
            
            # Predict Sentiment in real-time
            pred_sent = analyze_sentiment(new_cat, new_desc)
            st.caption(f"Predicted Sentiment: **{pred_sent}**")
            
            submit = st.form_submit_button("Log Transaction")
            
            if submit and new_amount > 0:
                new_row = {
                    'Date': new_date.strftime('%Y-%m-%d'),
                    'Category': new_cat,
                    'Amount': new_amount,
                    'Description': new_desc,
                    'Sentiment': analyze_sentiment(new_cat, new_desc)
                }
                df = pd.concat([load_data(), pd.DataFrame([new_row])], ignore_index=True)
                save_data(df)
                st.success(f"Log successful! {new_cat} ({pred_sent})")
                st.cache_data.clear()
                st.rerun()

    with col_hist:
        st.markdown("### 📜 Transaction Log")
        st.dataframe(filtered_df.sort_values(by='Date', ascending=False), use_container_width=True)

if __name__ == "__main__":
    main()
