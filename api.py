"""
✨ Cute House Price Predictor API ✨
A delightful API to predict house prices with style!
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np
from contextlib import asynccontextmanager

# Cute startup message
STARTUP_MESSAGES = [
    "🌸 Initializing magic...",
    "🎀 Loading models...",
    "✨ Ready to predict!",
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    for msg in STARTUP_MESSAGES:
        print(msg)
    yield

# Create the cute API app
app = FastAPI(
    title="🏠 House Price Predictor API",
    description="✨ A cute and cozy API to predict house prices! ✨",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware for cute cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model with cute loading animation
print("🎀 Loading XGBoost model...")
model = joblib.load("xgboost_house_price_model.pkl")
print("✅ Model loaded successfully!")

# Input model with cute field descriptions
class HouseInput(BaseModel):
    GrLivArea: float = Field(..., gt=0, lt=10000, description="🌿 Ground Living Area (sq ft)")
    BedroomAbvGr: int = Field(..., ge=0, le=20, description="🛏️ Number of bedrooms above ground")
    FullBath: int = Field(..., ge=0, le=10, description="🛁 Number of full bathrooms")
    TotalBsmtSF: float = Field(..., ge=0, lt=10000, description="🏚️ Basement area (sq ft)")
    GarageCars: int = Field(..., ge=0, le=10, description="🚗 Garage capacity (number of cars)")
    YearBuilt: int = Field(..., ge=1800, le=2025, description="📅 Year the house was built")
    LotArea: float = Field(..., gt=0, le=100000, description="🌺 Lot area (sq ft)")
    OverallQual: int = Field(..., ge=1, le=10, description="⭐ Overall quality rating (1-10)")

# Response model with cute formatting
class PredictionResponse(BaseModel):
    status: str = "✨ Success!"
    prediction: float
    formatted_prediction: str
    message: str = "🎉 Your dream home awaits!"
    details: dict

@app.get("/", tags=["🌸 Welcome"])
async def root():
    """🌟 A warm welcome to the cute API!"""
    return JSONResponse(content={
        "message": "🌸 Welcome to the House Price Predictor API! 🌸",
        "endpoints": {
            "POST /predict": "🔮 Get a house price prediction!",
            "GET /health": "💗 Check if the API is healthy and happy!",
            "GET /info": "📖 Learn more about this adorable API!",
        },
        "made_with": "💕 FastAPI + XGBoost + Love"
    })

@app.get("/health", tags=["💗 Health"])
async def health_check():
    """💗 Check the API's health status"""
    return JSONResponse(content={
        "status": "💗 Healthy and ready to predict!",
        "model_loaded": True,
        "mood": "😊 Very happy!"
    })

@app.get("/info", tags=["📖 Info"])
async def get_info():
    """📖 Get information about this cute API"""
    return JSONResponse(content={
        "name": "🏠 House Price Predictor API",
        "version": "1.0.0",
        "description": "✨ A delightful API to predict house prices with style!",
        "features": [
            "🎀 Cute and friendly responses",
            "🔮 Accurate XGBoost predictions",
            "🌸 Easy to use endpoints",
        ],
        "author": "Made with 💕",
    })

@app.post("/predict", response_model=PredictionResponse, tags=["🔮 Predict"])
async def predict_price(input_data: HouseInput):
    """
    🔮 Predict the price of a house!
    
    Enter the house details and get a magical price prediction! ✨
    """
    try:
        # Prepare input data
        input_array = np.array([[
            input_data.GrLivArea,
            input_data.BedroomAbvGr,
            input_data.FullBath,
            input_data.TotalBsmtSF,
            input_data.GarageCars,
            input_data.YearBuilt,
            input_data.LotArea,
            input_data.OverallQual
        ]])
        
        # Make prediction
        prediction = model.predict(input_array)[0]
        
        # Create cute response
        response = PredictionResponse(
            status="✨ Success!",
            prediction=round(prediction, 2),
            formatted_prediction=f"${prediction:,.2f}",
            message="🎉 Your dream home awaits!",
            details={
                "ground_living_area": input_data.GrLivArea,
                "bedrooms": input_data.BedroomAbvGr,
                "bathrooms": input_data.FullBath,
                "basement_area": input_data.TotalBsmtSF,
                "garage_cars": input_data.GarageCars,
                "year_built": input_data.YearBuilt,
                "lot_area": input_data.LotArea,
                "quality": input_data.OverallQual,
            }
        )
        
        return response
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"💔 Oops! Something went wrong: {str(e)}"
        )

@app.post("/predict/raw", tags=["🔮 Predict"])
async def predict_price_raw(input_data: HouseInput):
    """
    Get a raw numeric prediction without the cute formatting!
    """
    try:
        input_array = np.array([[
            input_data.GrLivArea,
            input_data.BedroomAbvGr,
            input_data.FullBath,
            input_data.TotalBsmtSF,
            input_data.GarageCars,
            input_data.YearBuilt,
            input_data.LotArea,
            input_data.OverallQual
        ]])
        
        prediction = model.predict(input_array)[0]
        
        return JSONResponse(content={
            "prediction": round(prediction, 2),
            "formatted": f"${prediction:,.2f}"
        })
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"💔 Error: {str(e)}"
        )

# Print cute startup message
print("\n" + "="*50)
print("🌸 Cute House Price Predictor API 🌸")
print("="*50)
print("✨ Server is ready!")
print("📍 Endpoints:")
print("   • GET  /           - Welcome message")
print("   • GET  /health     - Health check")
print("   • GET  /info       - API info")
print("   • POST /predict    - Get prediction (cute format)")
print("   • POST /predict/raw - Get raw prediction")
print("="*50)

