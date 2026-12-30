
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image, UnidentifiedImageError
from io import BytesIO

from ml_api.model_loader import load_model
from ml_api.prediction import predict_flower


# Load model when application starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading Flower Classification Model...")

    load_model()

    print("Flora AI API is ready!")

    yield

    print("Flora AI API shutting down...")


# Create FastAPI application
app = FastAPI(
    title="Flora AI API",
    description="Flower Classification using TensorFlow CNN",
    version="1.0.0",
    lifespan=lifespan
)


# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Home route
@app.get("/")
def home():

    return {
        "message": "Welcome to Flora AI API",
        "status": "Running"
    }


# Prediction route
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Validate file type
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are supported."
        )

    try:

        contents = await file.read()

        image = Image.open(BytesIO(contents))

        result = predict_flower(image)

        return {
            "success": True,
            "filename": file.filename,
            "prediction": result
        }

    except (UnidentifiedImageError, OSError):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

    finally:

        await file.close()
