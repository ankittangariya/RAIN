"""
Rainfall Prediction Frontend
Run with: streamlit run rainfall_frontend.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date, timedelta

# Page config
st.set_page_config(
    page_title="🌧️ Rainfall Predictor",
    page_icon="🌧️",
    layout="centered"
)

# Load model and data
@st.cache_resource
def load_model():
    return joblib.load('/home/ankit/IPYNB/rainfall_model.joblib')

@st.cache_data
def load_data():
    df = pd.read_csv('/home/ankit/IPYNB/rainfall_data.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df

# Prediction function
def predict_rainfall(date_input, model, df):
    """Predict rainfall for a given date."""
    date_val = pd.to_datetime(date_input)
    
    # Get features
    day_of_year = date_val.dayofyear
    month = date_val.month
    week = date_val.isocalendar().week
    is_monsoon = 1 if month in [6, 7, 8, 9] else 0
    
    # Get lag features from historical data
    recent = df[df['date'] < date_val].tail(7)
    if len(recent) < 7:
        return None, "Not enough historical data for this date"
    
    rainfall_lag1 = recent['rainfall'].iloc[-1]
    rainfall_lag2 = recent['rainfall'].iloc[-2]
    rainfall_lag3 = recent['rainfall'].iloc[-3]
    rainfall_rolling7 = recent['rainfall'].mean()
    
    features = np.array([[day_of_year, month, week, is_monsoon,
                         rainfall_lag1, rainfall_lag2, rainfall_lag3, rainfall_rolling7]])
    
    prediction = model.predict(features)[0]
    return max(0, prediction), None

# Main app
def main():
    st.title("🌧️ Rainfall Prediction")
    st.markdown("Predict rainfall for Delhi region (28.5°N, 77°E) using Machine Learning")
    
    # Load resources
    try:
        model = load_model()
        df = load_data()
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.info("Please run the notebook first to save the model.")
        return
    
    st.divider()
    
    # Input section
    st.subheader("📅 Select Date")
    
    date_input = st.date_input(
        "Select date",
        value=date(2024, 7, 15),
        min_value=date(2020, 1, 1),
        max_value=date(2030, 12, 31)
    )
    
    st.divider()
    
    # Predict button
    if st.button("🔮 Predict Rainfall", type="primary", use_container_width=True):
        selected_date = date_input
        
        with st.spinner("Predicting..."):
            prediction, error = predict_rainfall(selected_date, model, df)
        
        if error:
            st.error(f"❌ {error}")
        else:
            st.divider()
            st.subheader("📊 Prediction Result")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    label="📅 Date",
                    value=selected_date.strftime("%d %B %Y")
                )
            
            with col2:
                st.metric(
                    label="🌧️ Predicted Rainfall",
                    value=f"{prediction:.2f} mm"
                )
            
            # Rainfall interpretation
            if prediction < 2.5:
                st.info("☀️ **Light/No Rain** - Expect dry conditions")
            elif prediction < 10:
                st.success("🌦️ **Light Rain** - Carry an umbrella just in case")
            elif prediction < 35:
                st.warning("🌧️ **Moderate Rain** - Expect wet conditions")
            elif prediction < 65:
                st.warning("⛈️ **Heavy Rain** - Plan indoor activities")
            else:
                st.error("🌊 **Very Heavy Rain** - Possible flooding, stay safe!")
            
            # Show monsoon status
            if selected_date.month in [6, 7, 8, 9]:
                st.info("🌀 **Monsoon Season** - Higher rainfall expected")
    
    st.divider()
    
    # Historical data section
    with st.expander("📈 View Historical Data"):
        st.dataframe(
            df[['date', 'rainfall', 'month', 'is_monsoon']].tail(30),
            use_container_width=True
        )
        
        # Monthly average chart
        st.subheader("Monthly Average Rainfall")
        monthly_avg = df.groupby('month')['rainfall'].mean()
        st.bar_chart(monthly_avg)
    
    # About section
    with st.expander("ℹ️ About this model"):
        st.markdown("""
        **Model:** Linear Regression
        
        **Features used:**
        - Day of year
        - Month
        - Week number
        - Monsoon indicator (June-September)
        - Previous 3 days' rainfall
        - 7-day rolling average
        
        **Data:** India Meteorological Department (IMD) 2024 gridded rainfall data
        
        **Location:** Delhi region (28.5°N, 77.0°E)
        """)

if __name__ == "__main__":
    main()
