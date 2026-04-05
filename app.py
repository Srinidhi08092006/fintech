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
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: white; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 5px rgba(0,0,0,0.05); }
    div.stButton > button:first-child { background-color: #007bff; color: white; border-radius: 5px; width: 100%; height: 50px; font-size: 18px; }
    .sentiment-happy { color: #28a745; font-weight: bold; }
    .sentiment-sad { color: #dc3545; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# --- CONFIG ---
FILE_PATH = "expenses.csv"
CATEGORIES = ['Food', 'Transport', 'Shopping', 'Bills', 'Others']

# --- SENTIMENT ENGINE ---
def analyze_sentiment(category, description):
    desc = str(description).lower()
    happy_keywords = ['gift', 'movie', 'hobby', 'decor', 'gym', 'friend', 'snack', 'restaurant', 'coffee', 'treat', 'party', 'vacation', 'fun']
    sad_keywords = ['bill', 'tax', 'fine', 'medical', 'rent', 'insurance', 'water', 'electricity', 'debt', 'repair', 'loan', 'emergency']
    if any(k in desc for k in happy_keywords): return 'Happy 😊'
    if any(k in desc for k in sad_keywords): return 'Sad 😔'
    if category in ['Shopping', 'Others']: return 'Happy 😊'
    if category in ['Bills']: return 'Sad 😔'
    return 'Neutral 😐'

# --- DATA PERSISTENCE ---
def load_data_from_disk():
    if os.path.exists(FILE_PATH):
        df = pd.read_csv(FILE_PATH)
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.dropna(subset=['Date'])
        if 'Sentiment' not in df.columns:
            df['Sentiment'] = df.apply(lambda x: analyze_sentiment(x['Category'], x['Description']), axis=1)
            df.to_csv(FILE_PATH, index=False, date_format='%Y-%m-%d')
        return df
    return pd.DataFrame(columns=['Date', 'Category', 'Amount', 'Description', 'Sentiment'])

def save_data_to_disk(df):
    df.to_csv(FILE_PATH, index=False, date_format='%Y-%m-%d')

# --- SESSION STATE INITIALIZATION ---
if 'data' not in st.session_state:
    st.session_state['data'] = load_data_from_disk()

# --- HELPERS ---
def get_monthly_summary(df):
    now = datetime.now()
    return df[(df['Date'].dt.month == now.month) & (df['Date'].dt.year == now.year)]

def predict_next_month(df):
    if len(df) < 5: return None
    stats = df.copy()
    stats['MonthYear'] = stats['Date'].dt.to_period('M')
    monthly = stats.groupby('MonthYear')['Amount'].sum().reset_index()
    if len(monthly) < 2: return None
    monthly['Ordinal'] = range(len(monthly))
    model = LinearRegression().fit(monthly[['Ordinal']], monthly['Amount'])
    return max(0, round(model.predict(np.array([[len(monthly)]]))[0], 2))

# --- MAIN APP ---
def main():
    st.title("💰 Intelligent Expense Management Dashboard")
    st.caption("Real-Time Sentiment Analysis & Prediction 🧠")
    st.markdown("---")

    df = st.session_state['data']

    # --- SIDEBAR ---
    st.sidebar.header("⚙️ Controls")
    budget = st.sidebar.number_input("Monthly Budget ($)", min_value=1.0, value=2000.0, step=100.0)
    cats = st.sidebar.multiselect("Categories", options=CATEGORIES, default=CATEGORIES)
    sents = st.sidebar.multiselect("Sentiments", options=['Happy 😊', 'Sad 😔', 'Neutral 😐'], default=['Happy 😊', 'Sad 😔', 'Neutral 😐'])
    
    filtered_df = df[(df['Category'].isin(cats)) & (df['Sentiment'].isin(sents))]

    # --- KPI METRICS ---
    monthly_df = get_monthly_summary(df)
    total_m = monthly_df['Amount'].sum()
    happy_idx = (len(monthly_df[monthly_df['Sentiment'] == 'Happy 😊']) / len(monthly_df) * 100) if not monthly_df.empty else 0
    
    cols = st.columns(5)
    cols[0].metric("Spending", f"${total_m:,.2f}")
    cols[1].metric("Budget Left", f"${budget - total_m:,.2f}", delta=f"{budget - total_m:,.2f}")
    cols[2].metric("Happiness", f"{happy_idx:.1f}%")
    cols[3].metric("Top Drain", monthly_df.groupby('Category')['Amount'].sum().idxmax() if not monthly_df.empty else "N/A")
    pred = predict_next_month(df)
    cols[4].metric("Next Month 👀", f"${pred:,.2f}" if pred else "N/A")

    if total_m > budget: st.error(f"🚨 Over Limit by ${total_m - budget:,.2f}!")
    elif total_m > budget * 0.8: st.warning("⚠️ Approaching limit...")

    # --- CHARTS ---
    st.markdown("### 📊 Analytics")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.plotly_chart(px.bar(filtered_df.groupby('Category')['Amount'].sum().reset_index(), x='Category', y='Amount', color='Category'), use_container_width=True)
    with c2:
        st.plotly_chart(px.pie(filtered_df, names='Sentiment', hole=0.4, title="Emotions"), use_container_width=True)
    with c3:
        st.plotly_chart(px.pie(filtered_df.groupby('Category')['Amount'].sum().reset_index(), values='Amount', names='Category', title="Categories"), use_container_width=True)

    # --- FORM ---
    st.markdown("---")
    f_col1, f_col2 = st.columns([1, 2])
    with f_col1:
        st.markdown("### 📝 New Transaction")
        with st.form("add_form", clear_on_submit=True):
            d = st.date_input("Date", value=datetime.now())
            cat = st.selectbox("Category", options=CATEGORIES)
            amt = st.number_input("Amount ($)", min_value=0.1, step=1.0)
            desc = st.text_input("Description")
            if st.form_submit_button("SUBMIT"):
                new_row = pd.DataFrame([{
                    'Date': pd.to_datetime(d),
                    'Category': cat,
                    'Amount': amt,
                    'Description': desc,
                    'Sentiment': analyze_sentiment(cat, desc)
                }])
                st.session_state['data'] = pd.concat([st.session_state['data'], new_row], ignore_index=True)
                save_data_to_disk(st.session_state['data'])
                st.success("Added successfully! Refreshing dashboard...")
                st.rerun()

    with f_col2:
        st.markdown("### 📜 Transaction Log")
        st.dataframe(filtered_df.sort_values('Date', ascending=False), use_container_width=True)

if __name__ == "__main__":
    main()
