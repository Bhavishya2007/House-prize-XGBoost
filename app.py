import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("xgboost_house_price_model.pkl")

# Page config
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

# Custom CSS with beautiful colors
st.markdown("""
    <style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Title styling */
    .title {
        text-align: center;
        font-size: 48px;
        font-weight: bold;
        color: #fff;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        margin-bottom: 10px;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    /* Subtext styling */
    .subtext {
        text-align: center;
        color: #f0f0f0;
        font-size: 18px;
        margin-bottom: 30px;
    }
    
    /* Prediction box with rainbow gradient */
    .prediction-box {
        padding: 30px;
        border-radius: 20px;
        background: linear-gradient(45deg, #ff6b6b, #feca57, #48dbfb, #ff9ff3);
        background-size: 300% 300%;
        animation: rainbow 3s ease infinite;
        text-align: center;
        font-size: 28px;
        font-weight: bold;
        color: #fff;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        margin-top: 20px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }
    
    @keyframes rainbow {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Form styling */
    .stForm {
        background: rgba(255, 255, 255, 0.95);
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.2);
    }
    
    /* Input field styling */
    .stNumberInput {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 15px;
        border-radius: 15px;
        margin-bottom: 15px;
    }
    
    .stNumberInput label {
        color: #5f27cd !important;
        font-weight: bold;
        font-size: 16px;
        margin-bottom: 8px;
        display: block;
    }
    
    .stNumberInput input {
        background: #ffffff !important;
        border: 2px solid #667eea !important;
        border-radius: 10px !important;
        color: #333 !important;
        font-size: 18px !important;
        padding: 10px !important;
    }
    
    .stNumberInput input:focus {
        border-color: #ff6b6b !important;
        box-shadow: 0 0 10px rgba(255, 107, 107, 0.5) !important;
    }
    
    /* Section header styling */
    h3 {
        color: #ffffff !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        font-size: 28px;
        text-align: center;
        margin-bottom: 20px;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(45deg, #ff6b6b, #feca57);
        color: white;
        font-weight: bold;
        font-size: 20px;
        padding: 15px 50px;
        border-radius: 30px;
        border: none;
        box-shadow: 0 5px 20px rgba(255, 107, 107, 0.4);
        transition: all 0.3s ease;
        margin-top: 20px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(255, 107, 107, 0.6);
    }
    
    /* Header gradient */
    header {
        background: transparent !important;
    }
    
    /* Emoji decoration */
    .emoji-decoration {
        font-size: 50px;
        text-align: center;
        margin: 15px 0;
        letter-spacing: 10px;
    }
    
    /* Help text styling */
    .stNumberInput [data-testid="stHelpTooltip"] {
        color: #667eea;
    }
    
    /* Column styling */
    div[data-testid="stColumn"] {
        padding: 10px;
    }
    
    /* Success message styling */
    .success-message {
        color: #28a745;
        font-size: 18px;
        text-align: center;
        margin-top: 10px;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #ffffff;
        font-size: 14px;
        margin-top: 30px;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.3);
    }
    </style>
""", unsafe_allow_html=True)

# Emoji decoration
st.markdown('<div class="emoji-decoration">🏠 💕 🌟 🏡 ✨</div>', unsafe_allow_html=True)

# Title with emoji
st.markdown('<div class="title">🏠 House Price Predictor 🌟</div>', unsafe_allow_html=True)
st.markdown('<div class="subtext">✨ Enter your dream house details below and get a magical prediction! ✨</div>', unsafe_allow_html=True)

st.write("")  # Spacing

# Input form with beautiful styling
with st.form("prediction_form"):
    st.markdown("### 🎨 House Details")
    
    # Create colorful columns with better spacing
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 15px;
            text-align: center;
        ">
            <span style="font-size: 24px;">🌿</span>
            <br>
            <label style="color: #5f27cd; font-weight: bold; font-size: 14px;">Ground Living Area (sq ft)</label>
        </div>
        """, unsafe_allow_html=True)
        GrLivArea = st.number_input("Ground Living Area (sq ft)", min_value=100, max_value=5000, value=1500, label_visibility="collapsed")
        
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 15px;
            text-align: center;
        ">
            <span style="font-size: 24px;">🛏️</span>
            <br>
            <label style="color: #5f27cd; font-weight: bold; font-size: 14px;">Bedrooms Above Ground</label>
        </div>
        """, unsafe_allow_html=True)
        BedroomAbvGr = st.number_input("Bedrooms Above Ground", min_value=1, max_value=10, value=3, label_visibility="collapsed")
        
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 15px;
            text-align: center;
        ">
            <span style="font-size: 24px;">🛁</span>
            <br>
            <label style="color: #5f27cd; font-weight: bold; font-size: 14px;">Full Bathrooms</label>
        </div>
        """, unsafe_allow_html=True)
        FullBath = st.number_input("Full Bathrooms", min_value=1, max_value=5, value=2, label_visibility="collapsed")
        
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 15px;
            text-align: center;
        ">
            <span style="font-size: 24px;">🏚️</span>
            <br>
            <label style="color: #5f27cd; font-weight: bold; font-size: 14px;">Basement Area (sq ft)</label>
        </div>
        """, unsafe_allow_html=True)
        TotalBsmtSF = st.number_input("Basement Area (sq ft)", min_value=0, max_value=3000, value=800, label_visibility="collapsed")
    
    with col2:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 15px;
            text-align: center;
        ">
            <span style="font-size: 24px;">🚗</span>
            <br>
            <label style="color: #5f27cd; font-weight: bold; font-size: 14px;">Garage Capacity (cars)</label>
        </div>
        """, unsafe_allow_html=True)
        GarageCars = st.number_input("Garage Capacity (cars)", min_value=0, max_value=5, value=2, label_visibility="collapsed")
        
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 15px;
            text-align: center;
        ">
            <span style="font-size: 24px;">📅</span>
            <br>
            <label style="color: #5f27cd; font-weight: bold; font-size: 14px;">Year Built</label>
        </div>
        """, unsafe_allow_html=True)
        YearBuilt = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000, label_visibility="collapsed")
        
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 15px;
            text-align: center;
        ">
            <span style="font-size: 24px;">🌺</span>
            <br>
            <label style="color: #5f27cd; font-weight: bold; font-size: 14px;">Lot Area (sq ft)</label>
        </div>
        """, unsafe_allow_html=True)
        LotArea = st.number_input("Lot Area (sq ft)", min_value=1000, max_value=50000, value=8000, label_visibility="collapsed")
        
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 15px;
            text-align: center;
        ">
            <span style="font-size: 24px;">⭐</span>
            <br>
            <label style="color: #5f27cd; font-weight: bold; font-size: 14px;">Overall Quality (1-10)</label>
        </div>
        """, unsafe_allow_html=True)
        OverallQual = st.number_input("Overall Quality (1-10)", min_value=1, max_value=10, value=7, label_visibility="collapsed")

    st.write("")
    
    submit = st.form_submit_button("🔮 Predict My Dream Home Price! 🏡")

# Prediction
if submit:
    input_data = np.array([[GrLivArea, BedroomAbvGr, FullBath,
                            TotalBsmtSF, GarageCars, YearBuilt,
                            LotArea, OverallQual]])

    prediction = model.predict(input_data)[0]

    # Cute celebration message
    st.balloons()
    
    st.markdown(
        f'''
        <div class="prediction-box">
        🎉 Predicted Price: ${prediction:,.2f} 🎉
        </div>
        ''',
        unsafe_allow_html=True
    )
    
    # Additional cute messages based on price range
    if prediction > 500000:
        st.markdown("💎🌟 **Wow! A luxury dream home!** 🌟💎")
    elif prediction > 300000:
        st.markdown("🏡✨ **A wonderful family home!** ✨🏡")
    elif prediction > 150000:
        st.markdown("🏠💕 **A cozy and sweet place!** 💕🏠")
    else:
        st.markdown("🌸🏠 **An affordable gem!** 🏠🌸")

# Footer
st.markdown(
    '<div class="footer">💖 Made with ❤️ using XGBoost & Streamlit 💖</div>',
    unsafe_allow_html=True
)
