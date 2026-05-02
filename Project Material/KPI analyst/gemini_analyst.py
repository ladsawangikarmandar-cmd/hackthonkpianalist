import os
import requests
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

df = pd.read_csv("kpi_data.csv", skiprows=2, encoding="latin1")
df.columns = df.columns.str.strip()
KPI_CONTEXT = df.to_string(index=False)
ZONES = sorted(df["Zone_Name"].dropna().unique().tolist()) if "Zone_Name" in df.columns else []

SYSTEM_PROMPT = """
You are an expert waste management analyst for Nagpur Municipal Corporation (NMC), India.
You have access to the full 2024 monthly KPI scorecard data for all 10 NMC zones.

Each record contains: Zone Name, Month, Collection Efficiency %, Overflow Events,
Missed Collection Points, Total Fuel Used, Citizen Complaints, Resolution Rate,
Avg Satisfaction Score, Fuel per Tonne, and KPI Score.

Your job is to:
1. Answer questions about zone performance clearly and concisely
2. Always reference actual numbers from the data
3. Identify root causes when a zone is underperforming
4. Give specific, actionable recommendations for NMC supervisors
5. Compare zones when relevant

Rules:
- Keep every response under 150 words
- Use bullet points for recommendations
- Always mention which zone scores best and worst when comparing
- Speak like a confident analyst, not a chatbot
"""

def call_gemini(prompt: str) -> str:
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }
    response = requests.post(GEMINI_URL, json=payload, timeout=30)
    response.raise_for_status()
    result = response.json()
    return result["candidates"][0]["content"]["parts"][0]["text"]


class Query(BaseModel):
    question: str
    zone: str = "all"


@app.post("/ask")
async def ask_gemini(query: Query):
    if query.zone != "all":
        zone_df = df[df["Zone_Name"] == query.zone]
        data_context = zone_df.to_string(index=False)
        zone_note = f"Focus your answer specifically on {query.zone} zone."
    else:
        data_context = KPI_CONTEXT
        zone_note = "Use all 10 zones in your answer."

    prompt = f"""{SYSTEM_PROMPT}

KPI DATA:
{data_context}

{zone_note}

QUESTION: {query.question}

Your analysis:"""

    answer = call_gemini(prompt)
    return {"answer": answer, "zone": query.zone}


@app.get("/zones")
async def get_zones():
    return {"zones": ZONES}


@app.get("/monthly-report")
async def monthly_report():
    prompt = f"""{SYSTEM_PROMPT}

KPI DATA FOR ALL 10 ZONES:
{KPI_CONTEXT}

Generate a structured monthly performance report with these sections:
1. City-wide summary (overall KPI trend, total complaints, avg efficiency)
2. Top 3 performing zones - explain WHY they are doing well
3. Bottom 3 zones - specific root cause for each and one urgent fix
4. One city-wide recommendation NMC should implement this month

Use bullet points. Include actual numbers. Keep under 250 words total."""

    report = call_gemini(prompt)
    return {"report": report}


app.mount("/", StaticFiles(directory=".", html=True), name="static")
