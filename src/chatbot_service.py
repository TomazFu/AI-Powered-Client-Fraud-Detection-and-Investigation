import os
import re
import logging
from google import genai
from google.genai import types
from pinecone import Pinecone
import json

logger = logging.getLogger(__name__)

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
PINECONE_API_KEY = (os.getenv("PINECONE_API_KEY") or "").strip()
PINECONE_INDEX_NAME = (os.getenv("PINECONE_INDEX_NAME") or "fraud-cases-gemini").strip()

pc = Pinecone(api_key=PINECONE_API_KEY) if PINECONE_API_KEY else None
index = pc.Index(PINECONE_INDEX_NAME) if pc else None


_genai_client = None


def _get_genai_client():
    # Create Gemini client on first use. Returns None if GEMINI_API_KEY not set.
    global _genai_client
    if _genai_client is None and GEMINI_API_KEY:
        _genai_client = genai.Client(api_key=GEMINI_API_KEY)
    return _genai_client


def _strip_markdown(text):
    
    if not text:
        return text
  
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"_(.+?)_", r"\1", text)
   
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*#+$", "", text, flags=re.MULTILINE)
   
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_gemini_embedding(text):   
    client = _get_genai_client()
    if not client:
        raise Exception("Gemini client not initialized. Set GEMINI_API_KEY in .env.")
    

    PINECONE_DIM = 1024
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=None,
    )
    values = result.embeddings[0].values
    return values[:PINECONE_DIM] if len(values) > PINECONE_DIM else values


def index_case_to_pinecone(case_doc):
    
    if not index:
        print("[WARNING] Pinecone index not initialized. Skipping indexing.")
        return False
    
    case_id = case_doc.get("case_id", "")
    user_id = case_doc.get("user_id", "")
    risk_score = case_doc.get("risk_score", 0)
    priority = case_doc.get("priority", "low")
    
    chunks = []
       
    overview = f"""
    Case ID: {case_id}
    User ID: {user_id}
    Risk Score: {risk_score}
    Priority: {priority}
    Status: Active fraud investigation
    """
    chunks.append(("overview", overview.strip()))
    
    
    events = case_doc.get("events", [])
    if events:
        events_text = f"Case {case_id} has {len(events)} flagged events:\n"
        for idx, event in enumerate(events, 1):
            event_type = event.get("event_type", "unknown")
            explanation = event.get("explanation", "No explanation")
            amount = event.get("amount", 0)
            events_text += f"{idx}. {event_type}: {explanation} (Amount: RM{amount})\n"
        chunks.append(("events", events_text.strip()))
    
    
    explanation = case_doc.get("explanation", "")
    if explanation:
        expl_text = f"AI Analysis for Case {case_id}: {explanation}"
        chunks.append(("explanation", expl_text))
    
    
    report_summary = case_doc.get("report_summary", "")
    if report_summary:
        chunks.append(("report", f"Investigation Report for Case {case_id}:\n{report_summary}"))
    
    
    vectors = []
    for chunk_type, chunk_text in chunks:
        try:
            embedding = get_gemini_embedding(chunk_text)
            vector_id = f"{case_id}_{chunk_type}"
            
            vectors.append({
                "id": vector_id,
                "values": embedding,
                "metadata": {
                    "case_id": case_id,
                    "user_id": user_id,
                    "chunk_type": chunk_type,
                    "text": chunk_text,
                    "risk_score": risk_score,
                    "priority": priority
                }
            })
        except Exception as e:
            print(f"[ERROR] Failed to embed chunk {chunk_type} for case {case_id}: {e}")
    
    
    if vectors:
        try:
            index.upsert(vectors=vectors)
            print(f"[SUCCESS] Indexed {len(vectors)} chunks for case {case_id}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to upsert vectors for case {case_id}: {e}")
            return False
    
    return False


def index_all_cases(cases):
    # Index all cases from the alerts data to Pinecone.
    if not index:
        print("[WARNING] Pinecone not configured. Skipping indexing.")
        return
    
    print(f"[INFO] Starting to index {len(cases)} cases to Pinecone...")
    success_count = 0
    
    for case in cases:
        if index_case_to_pinecone(case):
            success_count += 1
    
    print(f"[INFO] Successfully indexed {success_count}/{len(cases)} cases")


def query_case_context(user_message, case_id=None, top_k=3):

    # Query Pinecone for relevant case context based on user message.
    # If case_id is provided, filter results to that case only.

    if not index:
        return "Pinecone index not available. Please check configuration."
    
    try:
        
        query_vector = get_gemini_embedding(user_message)
        
        # Build filter
        filter_dict = {}
        if case_id:
            filter_dict["case_id"] = case_id
        
        # Query Pinecone
        search_results = index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            filter=filter_dict if filter_dict else None
        )
        
        # Extract context
        context_chunks = []
        if search_results.get("matches"):
            for match in search_results["matches"]:
                metadata = match.get("metadata", {})
                text = metadata.get("text", "")
                if text:
                    context_chunks.append(text)
        
        return "\n\n".join(context_chunks) if context_chunks else "No relevant information found."
    
    except Exception as e:
        print(f"[ERROR] Query failed: {e}")
        return f"Error retrieving context: {str(e)}"


def generate_chat_response(user_message, case_id=None, context=None):
    # Generate AI response using Gemini with RAG context.

    if not _get_genai_client():
        return "AI service not available. Please set GEMINI_API_KEY in .env."
    
    # Get relevant context
    if context is None:
        context = query_case_context(user_message, case_id)
    
    # Build system instruction
    if case_id:
        system_instruction = f"""You are a senior Fraud Analyst Assistant helping investigators analyze fraud cases.

You are currently analyzing Case {case_id}.

OFFICIAL CASE DATA:
{context}

USER QUESTION: {user_message}

INSTRUCTIONS:
- Answer ONLY based on the provided case data above
- Keep replies SHORT: 2-4 sentences or a few short bullet points. Do not write long paragraphs or essays
- Structure clearly with line breaks between points; no need for long intros or conclusions
- Do NOT use markdown: no asterisks (* or **), no hash symbols (#), no underscores for emphasis. Use plain text only
- Be professional and direct. If asked for recommendations, give 1-2 brief points
- If the question is off-topic, politely redirect in one sentence
- If data is not available, say so briefly
"""
    else:
       
        system_instruction = f"""You are a senior Fraud Analyst Assistant helping investigators understand fraud patterns across cases.

AVAILABLE CASE DATA:
{context}

USER QUESTION: {user_message}

INSTRUCTIONS:
- Answer ONLY based on the provided case data above
- Keep replies SHORT: 2-4 sentences or a few short bullet points. Do not write long paragraphs or essays
- Structure clearly with line breaks between points; no need for long intros or conclusions
- Do NOT use markdown: no asterisks (* or **), no hash symbols (#), no underscores for emphasis. Use plain text only
- Be professional and direct. You can reference cases by Case ID briefly
- If the question is off-topic, politely redirect in one sentence
- If data is not available, say so briefly
"""
    
    try:
        client = _get_genai_client()
        logger.info("Chat response: start case_id=%s message_len=%d", case_id, len(user_message))
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",  
            contents=system_instruction,
            config=types.GenerateContentConfig(temperature=0.4),
        )
        
        text = (response.text or "").strip()
        text = _strip_markdown(text)
        logger.info("Chat response: done case_id=%s response_len=%d", case_id, len(text))
        
        return text if text else "I couldn't generate a response. Please try again."
        
    except Exception as e:
        logger.exception("Chat response: failed case_id=%s error=%s", case_id, e)  # Changed to logger.exception for full traceback
        return "I encountered an error while analyzing the data. Please try again."


def validate_query_relevance(user_message):
    
    fraud_keywords = [
        "fraud", "case", "risk", "transaction", "money laundering", "aml",
        "suspicious", "investigation", "alert", "pattern", "user", "account",
        "deposit", "withdrawal", "transfer", "activity", "evidence"
    ]
    
    message_lower = user_message.lower()
    
    
    if any(keyword in message_lower for keyword in fraud_keywords):
        return True, ""
    
    
    off_topic_patterns = [
        "weather", "recipe", "sports", "movie", "joke", "game",
        "how are you", "tell me about yourself"
    ]
    
    if any(pattern in message_lower for pattern in off_topic_patterns):
        return False, "I'm specialized in fraud investigation and can only help with questions about fraud cases, risk analysis, and money laundering detection."
    
    
    return True, ""



def check_services_configured():
    
    status = {
        "gemini_configured": bool(GEMINI_API_KEY),
        "pinecone_configured": bool(PINECONE_API_KEY and pc and index),
        "ready": False
    }
    status["ready"] = status["gemini_configured"] and status["pinecone_configured"]
    return status