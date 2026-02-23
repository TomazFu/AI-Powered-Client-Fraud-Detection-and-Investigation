import json
import os
from dotenv import load_dotenv

_load_env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(_load_env)

from pinecone import Pinecone
from chatbot_service import get_gemini_embedding

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "fraud-cases-gemini").strip()
DATA_FILE = os.path.join(SCRIPT_DIR, "data", "prioritized_alerts.json")

if not PINECONE_API_KEY:
    raise ValueError("Set PINECONE_API_KEY in .env. Embeddings use GEMINI_API_KEY via chatbot_service.")
if not os.getenv("GEMINI_API_KEY", "").strip():
    raise ValueError("Set GEMINI_API_KEY in .env for embeddings.")

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

# helper
def serialize_case(case):
    text = f"Case ID: {case.get('case_id')} | User: {case.get('user_id')}\n"
    text += f"Priority: {str(case.get('priority')).upper()} | Risk Score: {case.get('risk_score')}\n"
    text += f"Total Amount at Risk: ${case.get('amount_at_risk', 0)}\n"
    
    if case.get('report_summary'):
        text += f"\n--- INVESTIGATOR SUMMARY ---\n{case['report_summary']}\n"
    
    text += "\n--- ACTIVITY TIMELINE ---\n"
    events = case.get('events', [])
    events.sort(key=lambda x: x.get('event_time', ''))

    for event in events:
        timestamp = event.get('event_time', 'Unknown Time')
        action = event.get('activity_action')
        if not action or action == 0:
            action = event.get('transaction_type')
        
        amount = event.get('amount', 0)
        risk = event.get('risk_score', 0)
        
        line = f"- {timestamp}: {action}"
        if amount > 0:
            line += f" of ${amount}"
        line += f" (Risk Score: {risk})"
        text += line + "\n"

    return text
-
def process_file():
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: Could not find {DATA_FILE}")
        return

    print(f"Reading {DATA_FILE}...")
    with open(DATA_FILE, 'r') as f:
        data = json.load(f)
    
    cases = data.get('cases', [])
    print(f"Found {len(cases)} cases. Uploading to Pinecone...")
    
    for case in cases:
        case_id = case['case_id']
        try:
            # get story
            text_payload = serialize_case(case)
            
            # embedding from Gemini
            vector_values = get_gemini_embedding(text_payload)
            
            # upload to Pinecone
            index.upsert(vectors=[{
                "id": case_id,
                "values": vector_values,
                "metadata": {
                    "text": text_payload,
                    "case_id": case_id,
                    "risk_score": case.get('risk_score', 0)
                }
            }])
            print(f"Uploaded: {case_id}")
            
        except Exception as e:
            print(f"Failed {case_id}: {e}")

    print("\nDone! Data is live in Pinecone (Gemini Edition).")

if __name__ == "__main__":
    process_file()