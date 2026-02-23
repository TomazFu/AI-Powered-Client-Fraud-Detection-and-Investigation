from flask import Flask, Response, jsonify, render_template, redirect, url_for, request
from flask_status import FlaskStatus
import json
import os
import threading
import markdown
from data_service import get_case_data, merge_activity_timeline, find_linked_accounts, build_linked_accounts_graph, graph_to_json
from alert_service import (
    save_alerts_for_dashboard,
    process_event_stream,
    enrich_all_cases_explanations,
)
from datetime import datetime
from report_engine import convert_html_to_pdf,generate_human_report
from dotenv import load_dotenv
from chatbot_service import (
    check_services_configured,
    validate_query_relevance,
    generate_chat_response,
)

load_dotenv()

app = Flask(__name__)
FlaskStatus(app)

# Per-case lock so only one request generates report_summary for a given case_id
_report_summary_locks = {}
_lock_factory_lock = threading.Lock()


def _lock_for_report_summary(case_id):
    with _lock_factory_lock:
        if case_id not in _report_summary_locks:
            _report_summary_locks[case_id] = threading.Lock()
        return _report_summary_locks[case_id]


def _get_alerts_file_path():
    current_directory = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_directory, "data", "prioritized_alerts.json")
    return os.path.normpath(file_path)


def _get_feedback_summary():
    app_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(app_dir, "data", "feedback.json")
    if not os.path.exists(filepath):
        return None
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            feedback_data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    if not feedback_data:
        return None
    from collections import Counter
    results = Counter((v.get("case_result") or "Requires Further Review").strip() for v in feedback_data.values() if isinstance(v, dict))
    parts = []
    if results.get("Fraud Confirmed"):
        parts.append(f"{results['Fraud Confirmed']} confirmed fraud")
    if results.get("Not Fraud"):
        parts.append(f"{results['Not Fraud']} cleared")
    under = results.get("Requires Further Review", 0) + sum(v for k, v in results.items() if k not in ("Fraud Confirmed", "Not Fraud"))
    if under:
        parts.append(f"{under} under review")
    if not parts:
        return None
    return "Investigations: " + " · ".join(parts) + "."


def _empty_alerts():
    return {
        "metadata": {
            "total_cases": 0,
            "total_flagged_events": 0,
            "generated_at": None,
            "priority_breakdown": {},
            "total_amount_at_risk": 0,
        },
        "cases": [],
    }


def load_alerts():
    file_path = _get_alerts_file_path()

    if not os.path.exists(file_path):
        return _empty_alerts()

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return _empty_alerts()


def _case_display_explanation(case):
    events = case.get("events") or []
    explanations = [e.get("explanation") for e in events if e.get("explanation")]
    if explanations:
        return explanations[0]
    return case.get("explanation") or "—"


def _write_alerts(data):
    file_path = _get_alerts_file_path()
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def case_doc_to_report_case(case_doc):
    #Build report-case dict from a case document 
    priority = (case_doc.get("priority") or "low").lower()
    risk_level = "HIGH" if priority in ("critical", "high") else "LOW"
    events = case_doc.get("events") or []
    flags = [e.get("explanation") or "Flagged" for e in events if e.get("explanation")]
    timeline = []
    for e in events:
        t = e.get("event_time") or "—"
        typ = e.get("event_type") or "event"
        expl = (e.get("explanation") or "")[:80]
        timeline.append(f"{t} {typ}: {expl}")
    return {
        "case_id": case_doc.get("case_id", ""),
        "user_id": case_doc.get("user_id", ""),
        "risk_score": case_doc.get("risk_score", 0),
        "risk_level": risk_level,
        "profile": {"declared_income": 0, "occupation": "N/A", "account_age_days": 0},
        "activity": {
            "total_deposit": 0,
            "total_withdrawal": 0,
            "rapid_transactions": False,
        },
        "access": {"vpn_used": False, "country": "Unknown", "new_device": False},
        "network": {"linked_accounts": 0, "shared_ip": False},
        "timeline": timeline or ["No events"],
        "flags": flags or ["Flagged by model."],
    }


def get_case_by_id(case_id):
    data = load_alerts()
    case_doc = next((c for c in data.get("cases", []) if c.get("case_id") == case_id), None)
    if case_doc:
        return case_doc_to_report_case(case_doc)
    return None


def _run_alert_refresh(csv_path, output_path):
    print("[DEBUG] _run_alert_refresh: step 1 process_event_stream (generate_explanations=False)")
    process_event_stream(
        csv_path,
        output_path=output_path,
        generate_explanations=False,
        save_every=None,
    )
    data = load_alerts()
    n_cases = len(data.get("cases") or [])
    print(f"[DEBUG] _run_alert_refresh: step 2 load_alerts got {n_cases} cases")
    if data.get("cases"):
        print(f"[DEBUG] _run_alert_refresh: step 3 calling enrich_all_cases_explanations with {n_cases} cases")
        enrich_all_cases_explanations(data, output_path)
    else:
        print("[DEBUG] _run_alert_refresh: no cases, skipping enrich")


def build_merged_timeline_for_report(case):
    #Build a list for the report timeline.
    user_id = case.get("user_id") or ""
    case_data = get_case_data(user_id) if user_id else None
    if case_data:
        raw = merge_activity_timeline(case_data)
        out = []
        for item in raw:
            t = item.get("time")
            time_str = str(t) if t is not None else "—"
            details = item.get("details") or {}
            event_type = (item.get("type") or "event").lower()
            if event_type == "transaction":
                amount = details.get("amount")
                txn_type = details.get("txn_type") or "Transaction"
                label = f"{txn_type}: {amount}" if amount is not None else txn_type
            else:
                label = details.get("activity_action") or "Activity"
            out.append({"type": event_type, "time_str": time_str, "label": label})
        return out
    # Fallback mechanism
    raw = case.get("timeline") or []
    if not raw:
        return []
    out = []
    for i, x in enumerate(raw):
        if isinstance(x, str):
            out.append({"type": "activity", "time_str": "", "label": x})
        elif isinstance(x, (list, tuple)) and len(x) >= 2:
            out.append({"type": (x[1] or "event").lower(), "time_str": str(x[0]) if x[0] else "", "label": str(x[2])[:80] if len(x) > 2 else str(x[1])})
        else:
            out.append({"type": "activity", "time_str": "", "label": str(x)})
    return out


# home → alerts
@app.route("/")
def home():
    return redirect(url_for("get_alerts_page"))


# alert json api
@app.route("/api/alerts")
def get_alerts_json():
    data = load_alerts()
    for c in data.get("cases", []):
        c["explanation"] = _case_display_explanation(c)
    return jsonify(data)


# alert refresh
@app.route("/alerts/refresh")
def refresh_alerts():
    output_path = _get_alerts_file_path()
    data_dir = os.path.dirname(output_path)
    save_alerts_for_dashboard([], output_path)
    csv_path = os.path.join(data_dir, "fraud_event_stream.csv")
    if os.path.exists(csv_path):
        _run_alert_refresh(csv_path, output_path)
    return redirect(url_for("get_alerts_page"))


# alert list html page
@app.route("/alerts")
def get_alerts_page():
    output_path = _get_alerts_file_path()
    data_dir = os.path.dirname(output_path)
    data = load_alerts()
    if not data.get("cases"):
        csv_path = os.path.join(data_dir, "fraud_event_stream.csv")
        if os.path.exists(csv_path):
            _run_alert_refresh(csv_path, output_path)
            data = load_alerts()
    cases = data.get("cases", [])
    for c in cases:
        c["explanation"] = _case_display_explanation(c)
    metadata = data.get("metadata", {})

    feedback_summary = _get_feedback_summary()
    return render_template("index.html", metadata=metadata, cases=cases, feedback_summary=feedback_summary)


# SAR report html
@app.route("/report/<case_id>")
def get_report(case_id):
    data = load_alerts()
    case_doc = next((c for c in data.get("cases", []) if c.get("case_id") == case_id), None)
    if not case_doc:
        return "<h1>Case Not Found</h1>", 404
    case = case_doc_to_report_case(case_doc)

    app_dir = os.path.dirname(os.path.abspath(__file__))
    feedback_filepath = os.path.join(app_dir, "data", "feedback.json")
    case_feedback_data = None

    if os.path.exists(feedback_filepath):
        try:
            with open(feedback_filepath, "r", encoding="utf-8") as f:
                feedback_data = json.load(f)
                case_feedback_data = feedback_data.get(case_id)
        except Exception as e:
            print(f"Error loading feedback file: {e}")

    user_id = case.get("user_id") or ""
    case_data = get_case_data(user_id) if user_id else None
    if case_data:
        if case_data.get("transactions"):
            total_deposit = sum(
                (t.get("amount") or 0) for t in case_data["transactions"]
                if (t.get("txn_type") or "").upper() == "CASH_IN"
            )
            total_withdrawal = sum(
                (t.get("amount") or 0) for t in case_data["transactions"]
                if (t.get("txn_type") or "").upper() in ("CASH_OUT", "TRANSFER", "PAYMENT")
            )
            case["activity"]["total_deposit"] = round(total_deposit, 2)
            case["activity"]["total_withdrawal"] = round(total_withdrawal, 2)
        first_row = case_data.get("transactions")[0] if case_data.get("transactions") else (case_data.get("activities")[0] if case_data.get("activities") else None)
        if first_row and first_row.get("country"):
            case["access"]["country"] = first_row.get("country")
    summary = case_doc.get("report_summary")
    if not summary:
        with _lock_for_report_summary(case_id):
            data = load_alerts()
            case_doc_inner = next((c for c in data.get("cases", []) if c.get("case_id") == case_id), None)
            summary = (case_doc_inner.get("report_summary") if case_doc_inner else None) or None
            if not summary:
                summary = generate_human_report(case)
                if case_doc_inner:
                    case_doc_inner["report_summary"] = summary
                    _write_alerts(data)
    merged_timeline = build_merged_timeline_for_report(case)
    linked_accounts = find_linked_accounts(user_id, case_data) if case_data else []
    G = build_linked_accounts_graph(user_id, linked_accounts)
    linked_accounts_graph_json = graph_to_json(G)
    return render_template(
        "case.html",
        case_id=case_id,
        case=case,
        case_feedback=case_feedback_data,
        summary=summary,
        merged_timeline=merged_timeline,
        linked_accounts=linked_accounts,
        linked_accounts_graph_json=linked_accounts_graph_json,
    )

def load_case_data(case_id):
    data = load_alerts()
    case_doc = next((c for c in data.get("cases", []) if c.get("case_id") == case_id), None)
    
    if not case_doc:
        print(f"[DEBUG] Case {case_id} not found in alerts data.")
        return None, None
    
    case_data = case_doc_to_report_case(case_doc)
    
    # Load feedback data
    app_dir = os.path.dirname(os.path.abspath(__file__))
    feedback_filepath = os.path.join(app_dir, "data", "feedback.json") 
    case_feedback_data = None

    print(f"[DEBUG] Looking for feedback in: {feedback_filepath}")
    print(f"[DEBUG] Checking if feedback file exists: {os.path.exists(feedback_filepath)}")
    
    if os.path.exists(feedback_filepath):
        try:
            with open(feedback_filepath, "r", encoding="utf-8") as f:
                feedback_data = json.load(f)
                print(f"[DEBUG] Loaded feedback data: {len(feedback_data)} entries")
                print(f"[DEBUG] Available case IDs: {list(feedback_data.keys())}")

                case_feedback_data = feedback_data.get(case_id)
                print(f"[DEBUG] Feedback for case {case_id}: {case_feedback_data}")
        except Exception as e:
            print(f"Error loading feedback file: {e}")
    else:
        print(f"[DEBUG] Feedback file does not exist at path: {feedback_filepath}")

    return case_data, case_feedback_data


@app.route("/case/<case_id>/feedback", methods=['GET', 'POST'])
def case_feedback(case_id):
    app_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(app_dir, "data", "feedback.json")

    print(f"[DEBUG] Feedback file path: {filepath}")

    if request.method == 'GET':
        # Form is now on the case page; redirect so old links still work
        return redirect(url_for("get_report", case_id=case_id) + "#feedback-form")
    
    elif request.method == 'POST':
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)

            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    feedback_data = json.load(f)
                    print(f"[DEBUG] POST - Loaded existing feedback data: {len(feedback_data)} entries")
            else:
                feedback_data = {}
                print(f"[DEBUG] POST - Creating new feedback data structure")
        except Exception as e:
            print(f"Error loading file: {e}")
            feedback_data = {}

        case_result = request.form['case_result']
        investigator_feedback = request.form.get('investigator_feedback', '')
        timestamp = datetime.now().strftime('%d-%m-%Y %H:%M:%S')

        feedback_data[case_id] = {
            'case_id': case_id,
            'case_result': case_result,
            'investigator_feedback': investigator_feedback,
            'timestamp': timestamp
        }

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(feedback_data, f, indent=2, ensure_ascii=False)
            
            print(f"[DEBUG] POST - Successfully saved feedback for case {case_id}")
            print(f"[DEBUG] POST - Total cases in file: {len(feedback_data)}")
            print(f"[DEBUG] POST - Saved data: {feedback_data[case_id]}")
            
        except Exception as e:
            print(f"Error saving file: {e}")
            return f"Error saving feedback: {e}", 500
        
        return redirect(url_for("get_report", case_id=case_id))


@app.route("/debug/feedback")
def debug_feedback():
    app_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(app_dir, "data", "feedback.json")
    
    debug_info = {
        "file_path": filepath,
        "file_exists": os.path.exists(filepath),
        "app_dir": app_dir
    }
    
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                feedback_data = json.load(f)
                debug_info["feedback_count"] = len(feedback_data)
                debug_info["feedback_data"] = feedback_data
        except Exception as e:
            debug_info["error"] = str(e)
    
    return jsonify(debug_info)


@app.route("/case/<case_id>")
def case_details(case_id):
    print(f"[DEBUG] case_details called for case_id: {case_id}")
    # Load case data and feedback using the updated function
    case_data, case_feedback_data = load_case_data(case_id)

    print(f"[DEBUG] case_details - case_data loaded: {case_data is not None}")
    print(f"[DEBUG] case_details - case_feedback_data loaded: {case_feedback_data}")
    
    if not case_data:
        return "<h1>Case Not Found</h1>", 404
    
    # Get additional data for the case view
    user_id = case_data.get("user_id") or ""
    raw_case_data = get_case_data(user_id) if user_id else None
    
    # Update case data with transaction totals if available
    if raw_case_data and raw_case_data.get("transactions"):
        total_deposit = sum(
            (t.get("amount") or 0) for t in raw_case_data["transactions"]
            if (t.get("txn_type") or "").upper() == "CASH_IN"
        )
        total_withdrawal = sum(
            (t.get("amount") or 0) for t in raw_case_data["transactions"]
            if (t.get("txn_type") or "").upper() in ("CASH_OUT", "TRANSFER", "PAYMENT")
        )
        case_data["activity"]["total_deposit"] = round(total_deposit, 2)
        case_data["activity"]["total_withdrawal"] = round(total_withdrawal, 2)
        
        # Update country info
        first_row = raw_case_data.get("transactions")[0] if raw_case_data.get("transactions") else (
            raw_case_data.get("activities")[0] if raw_case_data.get("activities") else None
        )
        if first_row and first_row.get("country"):
            case_data["access"]["country"] = first_row.get("country")
    
    # Load or generate summary
    data = load_alerts()
    case_doc = next((c for c in data.get("cases", []) if c.get("case_id") == case_id), None)
    summary = case_doc.get("report_summary") if case_doc else None
    
    if not summary:
        with _lock_for_report_summary(case_id):
            # Re-load to check if another thread generated it
            data = load_alerts()
            case_doc_inner = next((c for c in data.get("cases", []) if c.get("case_id") == case_id), None)
            summary = (case_doc_inner.get("report_summary") if case_doc_inner else None) or None
            if not summary:
                summary = generate_human_report(case_data)
                if case_doc_inner:
                    case_doc_inner["report_summary"] = summary
                    _write_alerts(data)
    
    # Build timeline and linked accounts
    merged_timeline = build_merged_timeline_for_report(case_data)
    linked_accounts = find_linked_accounts(user_id, raw_case_data) if raw_case_data else []
    G = build_linked_accounts_graph(user_id, linked_accounts)
    linked_accounts_graph_json = graph_to_json(G)
    
    return render_template(
        "case.html",
        case_id=case_id,
        case=case_data,
        case_feedback=case_feedback_data,
        summary=summary,
        merged_timeline=merged_timeline,
        linked_accounts=linked_accounts,
        linked_accounts_graph_json=linked_accounts_graph_json,
    )
        
#TESTINGGGGGGGGGGGGGGGGG
@app.route("/letter/<case_id>")
def get_letter_pdf_html(case_id):
    case = get_case_by_id(case_id)
    if not case:
        return "Case not found", 404
        
    user_id = case.get("user_id") or ""
    case_data = get_case_data(user_id) if user_id else None
    
    # Calculate totals
    if case_data and case_data.get("transactions"):
         total_deposit = sum((t.get("amount") or 0) for t in case_data["transactions"] if (t.get("txn_type") or "").upper() == "CASH_IN")
         total_withdrawal = sum((t.get("amount") or 0) for t in case_data["transactions"] if (t.get("txn_type") or "").upper() in ("CASH_OUT", "TRANSFER", "PAYMENT"))
         case["activity"]["total_deposit"] = round(total_deposit, 2)
         case["activity"]["total_withdrawal"] = round(total_withdrawal, 2)

    # Summary from prioritized_alerts.json (no LLM yet)
    data = load_alerts()
    case_doc = next((c for c in data.get("cases", []) if c.get("case_id") == case_id), None)
    summary = (case_doc.get("report_summary") if case_doc else None) or generate_human_report(case)
    merged_timeline = build_merged_timeline_for_report(case)
    linked_accounts = find_linked_accounts(user_id, case_data) if case_data else []

    # Separate Note from Recommendation
    note_content = summary
    recommendation_text = "Review and clear if no further concerns."
    
    if summary and "RECOMMENDATIONS:" in summary:
        parts = summary.split("RECOMMENDATIONS:")
        note_content = parts[0].strip()
        recommendation_text = parts[1].strip()

    # convert markdown -> html
    ai_note_html = markdown.markdown(note_content)
    recommendation_html = markdown.markdown(recommendation_text)

    # render html
    rendered_html = render_template(
        "formal_letter.html",
        case=case,
        date_str=datetime.now().strftime("%d %B %Y"),
        ai_note_html=ai_note_html,
        recommendation_html=recommendation_html,
        merged_timeline=merged_timeline,
        linked_accounts=linked_accounts
    )

    # generate pdf
    pdf_buffer = convert_html_to_pdf(rendered_html)
    
    if not pdf_buffer:
        return "Error generating PDF", 500

    return Response(
        pdf_buffer, 
        mimetype="application/pdf", 
        headers={"Content-Disposition": f"inline; filename=Formal_Letter_HTML_{case_id}.pdf"}
    )

@app.route("/api/chat", methods=["POST"])
def chat_endpoint():
    try:
        data = request.json
        user_message = data.get("message", "").strip()
        case_id = data.get("case_id")
        page_context = data.get("context", "dashboard")
        
        print(f"[CHAT] User asked: '{user_message}' | Case: {case_id} | Context: {page_context}")
        
        if not user_message:
            return jsonify({"reply": "Please ask me a question about fraud cases."}), 400
        
        # Check if services are configured
        services_status = check_services_configured()
        if not services_status["ready"]:
            error_msg = "Chatbot services are not fully configured. "
            if not services_status["gemini_configured"]:
                error_msg += "Missing GEMINI_API_KEY. "
            if not services_status["pinecone_configured"]:
                error_msg += "Missing PINECONE_API_KEY or index. "
            print(f"[CHAT ERROR] {error_msg}")
            return jsonify({"reply": error_msg}), 503
        
        # Validate query relevance
        is_relevant, rejection_msg = validate_query_relevance(user_message)
        if not is_relevant:
            return jsonify({"reply": rejection_msg})
        
        # Generate response
        bot_reply = generate_chat_response(user_message, case_id=case_id)
        
        print(f"[CHAT] Bot replied: {bot_reply[:100]}...")
        return jsonify({"reply": bot_reply})
    
    except Exception as e:
        print(f"[CHAT ERROR] {str(e)}")
        return jsonify({"reply": "I encountered an error while processing your question. Please try again."}), 500


@app.route("/api/chatbot/status")
def chatbot_status():
    status = check_services_configured()
    return jsonify(status)


# start server
if __name__ == "__main__":
    app.run(debug=True)










