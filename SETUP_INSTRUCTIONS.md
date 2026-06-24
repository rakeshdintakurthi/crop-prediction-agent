# 🌾 AI Crop Recommendation Agent - Setup Instructions

## Project Overview

This is a complete, production-ready AI-powered crop recommendation system built with Streamlit. The application helps farmers and agricultural professionals make data-driven decisions about crop selection based on soil and environmental conditions.

## Project Structure

```
crop_reccomend/
│
├── app.py                      # Main Streamlit application
├── database.py                 # SQLite database management
├── predict.py                  # ML model loading and predictions
├── requirements.txt            # Python dependencies
│
├── models/
│   ├── crop_model.pkl         # Trained scikit-learn model
│   └── label_encoder.pkl      # Label encoder for crop names
│
└── database/
    └── records.db             # SQLite database (created on first run)
```

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- streamlit>=1.28.0 - Web framework
- scikit-learn>=1.4.0 - ML library
- numpy>=1.26.0 - Numerical computing
- joblib>=1.3.0 - Model serialization
- plotly>=5.17.0 - Interactive charts
- pandas>=2.1.0 - Data manipulation
- python-dotenv>=1.0.0 - Environment variables

### 2. Verify Model Files

Ensure the following files exist in the `models/` directory:
- `crop_model.pkl` - Trained classification model
- `label_encoder.pkl` - Label encoder for crop names

## Running the Application

### Start the Streamlit App

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

### Alternative Methods

```bash
python -m streamlit run app.py
```

## Features

### 🏠 Home Page
- Project overview and features
- Quick statistics (total recommendations, most recommended crop)
- System status information

### 🌱 Crop Recommendation
- **Input Parameters:**
  - Soil nutrients: Nitrogen (N), Phosphorus (P), Potassium (K)
  - Environmental: Temperature, Humidity, pH, Rainfall
- **Features:**
  - Real-time AI predictions
  - Confidence scores
  - Personalized cultivation advice
  - Automatic database storage

### 📜 Cultivation History
- **All Records Tab:**
  - View complete recommendation history
  - Download as CSV
  - Statistical summary

- **Search Tab:**
  - Find recommendations by crop name
  - Export specific search results

- **Analytics Tab:**
  - Crop distribution pie chart
  - Recommendation frequency bar chart
  - Temperature and rainfall trends
  - Time-series analysis

### ℹ️ About Project
- Dataset information
- Machine learning model details
- System workflow explanation
- Technology stack overview

## Database Schema

### cultivation_records Table

```sql
CREATE TABLE cultivation_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    N REAL NOT NULL,           -- Nitrogen (ppm)
    P REAL NOT NULL,           -- Phosphorus (ppm)
    K REAL NOT NULL,           -- Potassium (ppm)
    temperature REAL NOT NULL, -- Temperature (°C)
    humidity REAL NOT NULL,    -- Humidity (%)
    ph REAL NOT NULL,          -- Soil pH
    rainfall REAL NOT NULL,    -- Rainfall (mm)
    recommended_crop TEXT NOT NULL
)
```

## Input Parameters Guide

### Soil Parameters

| Parameter | Range | Unit | Description |
|-----------|-------|------|-------------|
| Nitrogen (N) | 0-150 | ppm | Nitrogen content in soil |
| Phosphorus (P) | 0-150 | ppm | Phosphorus content in soil |
| Potassium (K) | 0-300 | ppm | Potassium content in soil |
| pH | 0-14 | - | Soil pH (7 = neutral) |

### Environmental Parameters

| Parameter | Range | Unit | Description |
|-----------|-------|------|-------------|
| Temperature | -10 to 50 | °C | Ambient temperature |
| Humidity | 0-100 | % | Relative humidity |
| Rainfall | 0-300 | mm | Annual rainfall |

## Supported Crops

The model can recommend from the following crop types:

- Rice
- Maize
- Chickpea
- Kidneybeans
- Pigeonpeas
- Mothbeans
- Mungbean
- Blackgram
- Lentil
- Pomegranate
- Banana
- Mango
- Grapes
- Watermelon
- Muskmelon
- Apple
- Orange
- Papaya
- Coconut
- Cotton

(Total: 20+ crop varieties)

## File Descriptions

### app.py
Main Streamlit application with:
- Multi-page navigation
- Responsive UI with custom CSS
- Input form for crop recommendation
- History management with search
- Analytics dashboard with Plotly charts
- Professional styling and layout

### database.py
Database management module providing:
- SQLite database initialization
- Record saving with timestamps
- Full history retrieval
- Search functionality by crop name
- Statistics calculations
- Recent records queries
- Record deletion capability

### predict.py
ML prediction module featuring:
- Scikit-learn model loading
- Label encoder initialization
- Feature prediction
- Confidence score calculation
- Error handling for model artifacts

### requirements.txt
Python package specifications for reproducible environments.

## Usage Workflow

1. **Gather Soil Data**
   - Test soil for N, P, K levels
   - Measure soil pH

2. **Collect Environmental Data**
   - Record temperature
   - Measure humidity
   - Note rainfall patterns

3. **Get Recommendation**
   - Navigate to "Crop Recommendation" page
   - Enter parameters
   - Click "Get Crop Recommendation"

4. **Review Results**
   - See recommended crop
   - Check confidence score
   - Read cultivation advice

5. **Track History**
   - View all past recommendations
   - Search by crop name
   - Export data for analysis
   - Analyze trends with charts

## Troubleshooting

### Models Not Found
- **Error**: "Could not find crop model"
- **Solution**: Ensure `models/crop_model.pkl` and `models/label_encoder.pkl` exist

### Database Errors
- **Error**: "Database initialization error"
- **Solution**: Check write permissions in the `database/` directory

### Import Errors
- **Error**: "No module named 'streamlit'"
- **Solution**: Run `pip install -r requirements.txt`

### Port Already in Use
- **Error**: "Address already in use"
- **Solution**: Use `streamlit run app.py --server.port 8502`

## Performance Tips

1. **Caching**: The model is cached in memory for faster predictions
2. **Database**: SQLite is optimized for read-heavy operations
3. **Charts**: Plotly charts are interactive and responsive

## Data Privacy

- All data is stored locally in SQLite
- No cloud synchronization
- Records can be deleted from history
- CSV exports are under user control

## Future Enhancements

- Multi-language support
- Advanced crop comparison
- Seasonal recommendations
- Integration with weather APIs
- Mobile-friendly layout
- User authentication
- Multi-user support with roles

## Support

For issues or improvements, consider:
- Checking the About page for system information
- Reviewing the sidebar tips
- Exporting data for external analysis
- Consulting agricultural extension services

## License

This project is provided as-is for agricultural decision support.

---

**Version**: 1.0.0  
**Last Updated**: 2024  
**Status**: Production Ready
