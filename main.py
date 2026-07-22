import json
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

app = FastAPI(title="Invoice Extraction API")

# Enable CORS for grader calls (e.g., Cloudflare Workers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Gemini Client (reads GEMINI_API_KEY from environment)
client = genai.Client()


class InvoiceExtraction(BaseModel):
    invoice_no: Optional[str] = Field(
        default=None, description="Invoice number, or null if not found"
    )
    date: Optional[str] = Field(
        default=None,
        description="Date in ISO format YYYY-MM-DD, or null if not found",
    )
    vendor: Optional[str] = Field(
        default=None,
        description="Vendor/Seller company name, or null if not found",
    )
    amount: Optional[float] = Field(
        default=None,
        description="Subtotal amount BEFORE tax as float, or null if not found",
    )
    tax: Optional[float] = Field(
        default=None,
        description="Tax amount ONLY as float, or null if not found",
    )
    currency: Optional[str] = Field(
        default=None,
        description="3-letter currency code (e.g. INR, USD, EUR), or null if not found",
    )


class ExtractionRequest(BaseModel):
    invoice_text: str


@app.post("/extract")
async def extract_invoice(request: ExtractionRequest):
    try:
        system_instruction = (
            "You are an expert invoice processing system.\n"
            "Rules:\n"
            "1. Extract structured invoice details accurately from the text.\n"
            "2. 'date' MUST be converted to YYYY-MM-DD ISO format.\n"
            "3. 'amount' is the SUBTOTAL before tax, as a float number.\n"
            "4. 'tax' is the tax amount ONLY, as a float number.\n"
            "5. 'currency' should be a standardized 3-letter currency symbol/code (e.g. INR for Rs., USD for $).\n"
            "6. Use null for any field that is missing or cannot be inferred."
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=request.invoice_text,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=InvoiceExtraction,
            ),
        )

        extracted_data = json.loads(response.text)
        return extracted_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))