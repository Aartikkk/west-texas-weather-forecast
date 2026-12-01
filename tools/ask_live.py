"""Ask the real assistant two questions (uses ANTHROPIC_API_KEY from .env; costs well under a cent).

Run:  .venv/Scripts/python.exe tools/ask_live.py
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from fastapi.testclient import TestClient

import app as api

QUESTIONS = [
    {"question": "Will tomorrow's heat hurt cotton at bloom?", "station": "USW00023042", "date": "2025-07-14"},
    {"question": "Should I worry about my sorghum tomorrow?", "station": "USW00023042"},
]

client = TestClient(api.app)
for q in QUESTIONS:
    r = client.post("/ask", json=q)
    print(f"\nQ: {q['question']}  ({q.get('date', 'newest forecast')})  -> HTTP {r.status_code}")
    body = r.json()
    if r.status_code != 200:
        print(body["detail"])
        continue
    f = body["forecast"]
    print(f"Forecast for {f['forecast_for']}: {f['forecast_high_f']} F, heat flag {f['heat_stress']}")
    print(f"A: {body['answer']}  ({len(body['answer'].split())} words)")
    for s in body["sources"]:
        print(f"  [{s['n']}] {s['title']}")
