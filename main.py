import os
import httpx  # Changed from 'requests' to 'httpx' for async support
from typing import Annotated, Dict
from dotenv import load_dotenv  # <-- Import dotenv

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    status,
    Header,
    Request,
)
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response

from datetime import datetime, timedelta

# --- Load Environment Variables ---
# This loads variables from a .env file into the process environment
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
API_TOKEN = os.getenv("API_TOKEN")

if not GEMINI_API_KEY or not API_TOKEN:
    raise ValueError("GEMINI_API_KEY and API_TOKEN must be set in your .env file.")

# --- In-memory Storage for Rate Limiting ---
request_timestamps: Dict[str, datetime] = {}
RATE_LIMIT_SECONDS = 60  # 1 minute
REQUESTS_PER_MINUTE = 5

# --- Security Dependency Injection ---
api_key_header = APIKeyHeader(name="X-API-Token", auto_error=False)

async def get_api_token(
    request: Request,
    x_api_token: Annotated[str, Header(alias="X-API-Token")] = None
):
    """
    Dependency to validate the API key from the request header.
    """
    if x_api_token and x_api_token == API_TOKEN:
        # Rate limiting check
        last_request_time = request_timestamps.get(x_api_token)
        current_time = datetime.now()

        if last_request_time and (current_time - last_request_time) < timedelta(seconds=RATE_LIMIT_SECONDS):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Try again in {RATE_LIMIT_SECONDS - (current_time - last_request_time).seconds} seconds."
            )

        request_timestamps[x_api_token] = current_time
        return True

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API token",
        headers={"WWW-Authenticate": "Bearer"},
    )

# --- FastAPI App Setup ---
app = FastAPI(
    title="Trade Opportunities API",
    description="A FastAPI service that analyzes market data and provides trade opportunity insights for specific sectors in India.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- API Routes ---
@app.get("/", dependencies=[Depends(get_api_token)])
def read_root():
    return {"message": "Welcome to the Trade Opportunities API!"}

@app.get("/analyze/{sector}", dependencies=[Depends(get_api_token)])
async def analyze_sector(sector: str):
    if not sector or not isinstance(sector, str):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Sector name must be a non-empty string."
        )

    search_query = f"current market news and trends for {sector} sector in India"
    print(f"Searching for: {search_query}")
    search_results_text = "Placeholder search results for " + search_query

    llm_prompt = f"""
        You are a seasoned financial analyst. Analyze the following market data and news
        for the {sector} sector in India. Provide a structured markdown report with trends,
        opportunities, and risks.

        Market Data:
        {search_results_text}
    """

    try:
        async with httpx.AsyncClient() as client:
            api_url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                "gemini-2.5-flash-preview-05-20:generateContent"
            )
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": GEMINI_API_KEY,
            }
            payload = {
                "contents": [{"parts": [{"text": llm_prompt}]}],
                "tools": [{"google_search": {}}],
            }

            response = await client.post(api_url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            gemini_response = response.json()
            markdown_report = gemini_response["candidates"][0]["content"]["parts"][0]["text"]

            return Response(content=markdown_report, media_type="text/markdown")

    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"AI service error: {e.response.text}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {str(e)}",
        )
