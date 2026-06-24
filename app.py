"""
AI-Powered Crop Recommendation Agent - Streamlit Application
This application provides crop recommendations based on soil and environmental parameters.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from pathlib import Path

from database import (
    initialize_database,
    save_cultivation_record,
    fetch_all_records,
    search_records_by_crop,
    get_total_recommendations,
    get_most_recommended_crop,
    get_crop_statistics,
    get_recent_records,
)
from predict import CropPredictor

# ============================================================================
# PAGE CONFIGURATION AND INITIALIZATION
# ============================================================================

st.set_page_config(
    page_title="AI Crop Recommendation Agent",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling
st.markdown(
    """
    <style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2d3436 0%, #636e72 100%);
    }
    
    /* Custom metric styling */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #2d3436;
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 5px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0, 0, 0, 0.2);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize database at startup
initialize_database()

# Load model at startup (cached for performance)
@st.cache_resource
def load_predictor():
    """Load the trained model and label encoder."""
    try:
        return CropPredictor()
    except FileNotFoundError as e:
        st.error(f"Error loading model: {e}")
        st.stop()

predictor = load_predictor()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_crop_advice(crop: str, temperature: float, rainfall: float) -> str:
    """
    Generate crop-specific cultivation advice based on environmental parameters.
    
    Args:
        crop: Name of the recommended crop
        temperature: Temperature in Celsius
        rainfall: Rainfall in millimeters
    
    Returns:
        Advice string specific to the crop
    """
    advice_map = {
        "Rice": f"Rice thrives in warm, humid climates. Current temp ({temperature}°C) and rainfall ({rainfall}mm) seem suitable for rice cultivation.",
        "Maize": f"Maize requires warm weather and moderate rainfall. Your conditions ({temperature}°C, {rainfall}mm) are good for maize growth.",
        "Chickpea": f"Chickpea prefers cooler weather and less rainfall. Current conditions ({temperature}°C, {rainfall}mm) appear favorable.",
        "Kidneybeans": f"Kidney beans need warm soil and moderate moisture. Your climate ({temperature}°C, {rainfall}mm) supports bean cultivation.",
        "Pigeonpeas": f"Pigeon peas are suited to warm, dry climates. Current conditions ({temperature}°C, {rainfall}mm) are appropriate.",
        "Mothbeans": f"Moth beans grow well in warm, arid regions. Your rainfall ({rainfall}mm) and temperature ({temperature}°C) match moth bean requirements.",
        "Mungbean": f"Mung beans need warm weather and moderate water. Current conditions ({temperature}°C, {rainfall}mm) support mung bean farming.",
        "Blackgram": f"Black gram thrives in warm climates with moderate rainfall. Your conditions ({temperature}°C, {rainfall}mm) are suitable.",
        "Lentil": f"Lentil prefers cool weather and lower rainfall. Current conditions ({temperature}°C, {rainfall}mm) are favorable for lentil cultivation.",
        "Pomegranate": f"Pomegranate grows well in warm, semi-arid climates. Your environment ({temperature}°C, {rainfall}mm) is ideal for pomegranate trees.",
        "Banana": f"Banana requires warm, humid conditions and high rainfall. Your climate ({temperature}°C, {rainfall}mm) supports banana cultivation.",
        "Mango": f"Mango trees thrive in tropical and subtropical climates. Your conditions ({temperature}°C, {rainfall}mm) are good for mango orchards.",
        "Grapes": f"Grapes prefer warm, dry conditions. Current weather ({temperature}°C, {rainfall}mm) suits grape cultivation.",
        "Watermelon": f"Watermelon needs warm weather and moderate water. Your conditions ({temperature}°C, {rainfall}mm) support watermelon farming.",
        "Muskmelon": f"Muskmelon requires warm, dry climate. Current conditions ({temperature}°C, {rainfall}mm) are suitable.",
        "Apple": f"Apple orchards need cooler temperatures. Your climate ({temperature}°C, {rainfall}mm) may work for apple cultivation.",
        "Orange": f"Orange trees thrive in subtropical zones. Your conditions ({temperature}°C, {rainfall}mm) support citrus farming.",
        "Papaya": f"Papaya grows in warm, tropical regions. Your climate ({temperature}°C, {rainfall}mm) is ideal.",
        "Coconut": f"Coconut palms need tropical warmth and moisture. Your conditions ({temperature}°C, {rainfall}mm) are suited.",
        "Cotton": f"Cotton prefers warm, relatively dry climates. Your environment ({temperature}°C, {rainfall}mm) supports cotton cultivation.",
    }
    
    return advice_map.get(
        crop,
        f"Based on temperature ({temperature}°C) and rainfall ({rainfall}mm), this crop is recommended for your region. Follow local agricultural best practices for optimal yield."
    )


def convert_df_to_csv(dataframe: pd.DataFrame) -> str:
    """Convert DataFrame to CSV format."""
    return dataframe.to_csv(index=False).encode('utf-8')


# ============================================================================
# PAGE: HOME
# ============================================================================

def home_page():
    """Display the home page with project overview."""
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown(
            """
            # 🌾 AI Crop Recommendation Agent
            
            Welcome to the AI-Powered Crop Recommendation System! This intelligent application
            helps farmers and agricultural professionals make data-driven decisions about 
            which crops to cultivate based on soil and environmental conditions.
            
            ## Key Features
            
            🤖 **AI-Powered Predictions**
            - Machine learning model trained on agricultural data
            - Accurate crop recommendations
            - Confidence scores for each prediction
            
            📊 **Data Management**
            - Automatic record storage in SQLite database
            - Complete cultivation history
            - Search and filter capabilities
            
            📈 **Analytics Dashboard**
            - Visual insights into recommendations
            - Crop statistics and trends
            - Performance metrics
            
            💾 **Data Export**
            - Download history as CSV
            - Share records with colleagues
            """
        )
    
    with col2:
        st.markdown(
            """
            ## How It Works
            
            **Step 1: Gather Parameters**
            - Collect soil data: Nitrogen (N), Phosphorus (P), Potassium (K)
            - Measure environmental factors: Temperature, Humidity, pH, Rainfall
            
            **Step 2: Get Recommendation**
            - Navigate to "Crop Recommendation"
            - Enter your parameters
            - Click "Recommend Crop"
            
            **Step 3: Review Results**
            - See the recommended crop
            - View confidence percentage
            - Read cultivation advice
            
            **Step 4: Track History**
            - All recommendations are automatically saved
            - Access your history anytime
            - Export data for further analysis
            
            ## About the Model
            
            Our machine learning model is trained on extensive agricultural data,
            considering various crop types and environmental conditions. The model
            provides reliable recommendations tailored to your specific growing conditions.
            """
        )
    
    st.markdown("---")
    
    # Display recent statistics
    st.markdown("### 📊 Quick Statistics")
    
    total_recs = get_total_recommendations()
    most_recommended = get_most_recommended_crop()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="Total Recommendations",
            value=total_recs,
            delta="All-time",
        )
    
    with col2:
        if most_recommended:
            st.metric(
                label="Most Recommended Crop",
                value=most_recommended,
            )
        else:
            st.metric(
                label="Most Recommended Crop",
                value="No data yet",
            )
    
    with col3:
        st.metric(
            label="System Status",
            value="Operational",
            delta="Ready",
        )


# ============================================================================
# PAGE: CROP RECOMMENDATION
# ============================================================================

def crop_recommendation_page():
    """Display the crop recommendation page with input form."""
    st.markdown("# 🌱 Crop Recommendation System")
    st.markdown(
        "Enter your soil and environmental parameters to receive AI-powered crop recommendations."
    )
    st.markdown("---")
    
    # Create input form with expanders for better organization
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🧪 Soil Properties")
        nitrogen = st.slider(
            "Nitrogen (N) - ppm",
            min_value=0.0,
            max_value=150.0,
            value=50.0,
            step=1.0,
            help="Nitrogen content in soil (0-150 ppm)"
        )
        
        phosphorus = st.slider(
            "Phosphorus (P) - ppm",
            min_value=0.0,
            max_value=150.0,
            value=40.0,
            step=1.0,
            help="Phosphorus content in soil (0-150 ppm)"
        )
        
        potassium = st.slider(
            "Potassium (K) - ppm",
            min_value=0.0,
            max_value=300.0,
            value=100.0,
            step=1.0,
            help="Potassium content in soil (0-300 ppm)"
        )
        
        ph = st.slider(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=7.0,
            step=0.1,
            help="Soil pH level (0-14, 7 is neutral)"
        )
    
    with col2:
        st.markdown("### 🌤️ Environmental Conditions")
        temperature = st.slider(
            "Temperature (°C)",
            min_value=-10.0,
            max_value=50.0,
            value=25.0,
            step=0.5,
            help="Ambient temperature in Celsius"
        )
        
        humidity = st.slider(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            step=1.0,
            help="Relative humidity percentage"
        )
        
        rainfall = st.slider(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=300.0,
            value=100.0,
            step=1.0,
            help="Annual rainfall in millimeters"
        )
    
    st.markdown("---")
    
    # Recommendation button
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        recommend_button = st.button(
            "🎯 Get Crop Recommendation",
            key="recommend_button",
            use_container_width=True,
        )
    
    # Process recommendation when button is clicked
    if recommend_button:
        try:
            with st.spinner("🔄 Analyzing soil and environmental conditions..."):
                # Make prediction
                features = [nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]
                predicted_crop, confidence = predictor.predict(features)
                
                # Generate advice
                advice = get_crop_advice(predicted_crop, temperature, rainfall)
                
                # Save to database
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                save_cultivation_record(
                    timestamp=timestamp,
                    nitrogen=nitrogen,
                    phosphorus=phosphorus,
                    potassium=potassium,
                    temperature=temperature,
                    humidity=humidity,
                    ph=ph,
                    rainfall=rainfall,
                    recommended_crop=predicted_crop,
                )
            
            # Display results
            st.success("✅ Prediction completed and saved to database!")
            st.markdown("---")
            
            # Create visually appealing result display
            result_col1, result_col2 = st.columns([1, 1])
            
            with result_col1:
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        padding: 30px;
                        border-radius: 10px;
                        text-align: center;
                        color: white;
                    ">
                        <h2 style="margin: 0; color: white;">Recommended Crop</h2>
                        <h1 style="margin: 10px 0; font-size: 48px; color: #FFD700;">{predicted_crop}</h1>
                        <h3 style="margin: 0; color: #FFD700;">Confidence: {confidence}%</h3>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            
            with result_col2:
                st.markdown("### 📋 Cultivation Advice")
                st.info(advice)
            
            st.markdown("---")
            
            # Display input parameters summary
            st.markdown("### 📊 Analyzed Parameters")
            params_df = pd.DataFrame({
                "Parameter": ["Nitrogen", "Phosphorus", "Potassium", "Temperature", "Humidity", "pH", "Rainfall"],
                "Value": [nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall],
                "Unit": ["ppm", "ppm", "ppm", "°C", "%", "pH", "mm"]
            })
            st.dataframe(params_df, use_container_width=True, hide_index=True)
            
            st.balloons()
            
        except Exception as e:
            st.error(f"❌ Error during prediction: {str(e)}")
            st.info("Please ensure the model files are available and all parameters are valid.")


# ============================================================================
# PAGE: CULTIVATION HISTORY
# ============================================================================

def history_page():
    """Display cultivation history with search and export features."""
    st.markdown("# 📜 Cultivation History")
    st.markdown("View and manage all your crop recommendations and predictions.")
    st.markdown("---")
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📋 All Records", "🔍 Search", "📊 Analytics"])
    
    with tab1:
        st.markdown("### All Cultivation Records")
        
        records = fetch_all_records()
        
        if records:
            df = pd.DataFrame(records)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp', ascending=False)
            
            # Display dataframe
            st.dataframe(
                df[['timestamp', 'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'recommended_crop']],
                use_container_width=True,
                hide_index=True,
            )
            
            # Export to CSV
            csv_data = convert_df_to_csv(df)
            st.download_button(
                label="📥 Download as CSV",
                data=csv_data,
                file_name=f"cultivation_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
            
            # Statistics
            st.markdown("---")
            st.markdown("### 📈 Quick Statistics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Records", len(df))
            
            with col2:
                st.metric("Unique Crops", df['recommended_crop'].nunique())
            
            with col3:
                st.metric("Avg Temperature", f"{df['temperature'].mean():.1f}°C")
            
            with col4:
                st.metric("Avg Rainfall", f"{df['rainfall'].mean():.1f}mm")
            
        else:
            st.info("📭 No cultivation records yet. Start by making a crop recommendation!")
    
    with tab2:
        st.markdown("### Search Recommendations")
        
        search_query = st.text_input("🔍 Enter crop name to search:")
        
        if search_query:
            search_results = search_records_by_crop(search_query)
            
            if search_results:
                df = pd.DataFrame(search_results)
                st.success(f"Found {len(df)} record(s) matching '{search_query}'")
                st.dataframe(
                    df[['timestamp', 'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'recommended_crop']],
                    use_container_width=True,
                    hide_index=True,
                )
                
                # Export search results
                csv_data = convert_df_to_csv(df)
                st.download_button(
                    label="📥 Download Search Results",
                    data=csv_data,
                    file_name=f"search_results_{search_query}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )
            else:
                st.warning(f"❌ No records found for '{search_query}'")
    
    with tab3:
        st.markdown("### History Analytics")
        
        records = fetch_all_records()
        
        if records:
            df = pd.DataFrame(records)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Crop distribution pie chart
                crop_stats = df['recommended_crop'].value_counts()
                fig = go.Figure(data=[go.Pie(
                    labels=crop_stats.index,
                    values=crop_stats.values,
                    hole=.3,
                )])
                fig.update_layout(title="🥧 Crop Distribution")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Crop frequency bar chart
                fig = px.bar(
                    crop_stats.reset_index().rename(columns={'index': 'Crop', 'recommended_crop': 'Count'}),
                    x='Crop',
                    y='Count',
                    title="📊 Crop Recommendations Count",
                    color='Count',
                    color_continuous_scale='Viridis'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Temperature and Rainfall trends
            col1, col2 = st.columns(2)
            
            with col1:
                df_sorted = df.sort_values('timestamp')
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_sorted['timestamp'],
                    y=df_sorted['temperature'],
                    mode='lines+markers',
                    name='Temperature (°C)',
                    line=dict(color='red'),
                ))
                fig.update_layout(title="🌡️ Temperature Trends", xaxis_title="Time", yaxis_title="Temperature (°C)")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_sorted['timestamp'],
                    y=df_sorted['rainfall'],
                    mode='lines+markers',
                    name='Rainfall (mm)',
                    line=dict(color='blue'),
                ))
                fig.update_layout(title="🌧️ Rainfall Trends", xaxis_title="Time", yaxis_title="Rainfall (mm)")
                st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.info("📭 No data available for analytics yet.")


# ============================================================================
# PAGE: ABOUT PROJECT
# ============================================================================

def about_page():
    """Display information about the project."""
    st.markdown("# ℹ️ About This Project")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown(
            """
            ## Project Overview
            
            The **AI Crop Recommendation Agent** is an intelligent system designed to help
            farmers and agricultural professionals optimize their crop selection based on
            soil and environmental conditions.
            
            ## Dataset Information
            
            The machine learning model was trained on comprehensive agricultural data including:
            
            - **Soil Parameters**: Nitrogen, Phosphorus, Potassium levels
            - **Environmental Factors**: Temperature, Humidity, pH level, Rainfall
            - **Crop Varieties**: 22 different crop types
            - **Geographic Coverage**: Multiple regions with diverse climatic conditions
            
            The dataset encompasses various growing seasons and conditions, ensuring robust
            predictions across different agricultural scenarios.
            """
        )
    
    with col2:
        st.markdown(
            """
            ## Machine Learning Model
            
            **Algorithm**: Scikit-Learn Classification Model
            
            **Model Characteristics**:
            - Trained on large-scale agricultural dataset
            - Robust feature engineering for soil and climate parameters
            - Optimized for accuracy and reliability
            - Provides confidence scores for each prediction
            
            **Input Features** (7 parameters):
            1. Nitrogen content (0-150 ppm)
            2. Phosphorus content (0-150 ppm)
            3. Potassium content (0-300 ppm)
            4. Temperature (-10 to 50°C)
            5. Humidity (0-100%)
            6. Soil pH (0-14)
            7. Rainfall (0-300 mm)
            """
        )
    
    st.markdown("---")
    
    st.markdown(
        """
        ## System Workflow
        
        ```
        User Input
           ↓
        [N, P, K, Temperature, Humidity, pH, Rainfall]
           ↓
        ML Model Processing
           ↓
        Crop Prediction + Confidence Score
           ↓
        Database Storage (SQLite)
           ↓
        Historical Record Saved
           ↓
        User Sees Recommendation & Advice
        ```
        """
    )
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(
            """
            ### 🎯 Key Features
            
            - Real-time crop recommendations
            - Confidence scores
            - Personalized advice
            - Complete history tracking
            - Data export capabilities
            """
        )
    
    with col2:
        st.markdown(
            """
            ### 🔧 Technology Stack
            
            - **Frontend**: Streamlit
            - **ML Framework**: Scikit-Learn
            - **Database**: SQLite
            - **Data Processing**: Pandas, NumPy
            - **Visualization**: Plotly
            """
        )
    
    with col3:
        st.markdown(
            """
            ### 📝 Version Information
            
            - **Application**: v1.0.0
            - **Status**: Production Ready
            - **Last Updated**: 2024
            - **Support**: Agricultural AI Team
            """
        )
    
    st.markdown("---")
    
    st.markdown(
        """
        ## How to Use
        
        1. **Go to Crop Recommendation**: Enter your soil and environmental parameters
        2. **Click Recommend**: Get instant AI-powered crop suggestions
        3. **View History**: Access all your past recommendations
        4. **Export Data**: Download your records as CSV for analysis
        5. **Analyze Trends**: Use the analytics dashboard to identify patterns
        
        ## Contact & Support
        
        For questions or feedback about this application, please contact our agricultural
        data science team. We're continuously improving the model and features based on
        user feedback and new agricultural research.
        """
    )


# ============================================================================
# MAIN APPLICATION LOGIC
# ============================================================================

def main():
    """Main application function."""
    # Sidebar navigation
    st.sidebar.markdown("# 🌾 Navigation")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "🌱 Crop Recommendation", "📜 History", "ℹ️ About"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        ### 📊 Quick Stats
        """
    )
    
    # Display quick stats in sidebar
    try:
        total_recs = get_total_recommendations()
        most_recommended = get_most_recommended_crop()
        
        st.sidebar.metric("Total Recommendations", total_recs)
        if most_recommended:
            st.sidebar.metric("Most Recommended", most_recommended)
    except Exception as e:
        st.sidebar.error(f"Error loading stats: {e}")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        ### 💡 Tips
        
        - Ensure accurate soil parameter measurements
        - Consider local climate patterns
        - Review past recommendations for patterns
        - Export data for further analysis
        """
    )
    
    # Route to correct page
    if page == "🏠 Home":
        home_page()
    elif page == "🌱 Crop Recommendation":
        crop_recommendation_page()
    elif page == "📜 History":
        history_page()
    elif page == "ℹ️ About":
        about_page()


if __name__ == "__main__":
    main()