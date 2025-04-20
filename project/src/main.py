from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os
import uvicorn
from routes import router  # Import the router from routes.py

# Load environment variables
load_dotenv()

# Check for OpenAI API key
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY in your .env file")

# Initialize FastAPI app
app = FastAPI(
    title="SHAMBA BOT - AI Agricultural Advisor",
    description="""
    SHAMBA BOT is an AI agricultural advisor that helps farmers with agricultural information.
    Upload agricultural documents and get expert farming advice in English or Swahili.
    """,
    version="1.0.0",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create directories
docs_dir = 'documents'
db_dir = 'shamba_bot_db'
os.makedirs(docs_dir, exist_ok=True)
os.makedirs(db_dir, exist_ok=True)

# Include the router from routes.py
app.include_router(router)

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )