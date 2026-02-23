import json
import logging
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)

# Debug: count every LLM explanation call to trace runaway usage
_llm_explanation_call_count = 0

if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)
import torch
from torch import nn
import joblib

load_dotenv()
client = genai.Client()

RISK_SCORE_THRESHOLD = 75  # fallback when fraud_probability not available
DEFAULT_FRAUD_PROB_THRESHOLD = 0.5
MAX_CASES_DASHBOARD = 10  # only process and show top N cases (saves LLM API usage)

THRESHOLD_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "data", "fraud_prob_threshold.json")
)

MODEL_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "data", "best_fraud_model.pth")
)
PREPROCESSOR_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "data", "fraud_preprocessor.joblib")
)

_PREPROCESSOR = None
_MODEL = None
_MODEL_INPUT_DIM = None


class FraudNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.fraud_head = nn.Linear(64, 1)
        self.risk_head = nn.Linear(64, 1)

    def forward(self, x):
        shared_out = self.shared(x)
        fraud_logits = self.fraud_head(shared_out).squeeze()
        risk_out = self.risk_head(shared_out).squeeze()
        return fraud_logits, risk_out


def _load_preprocessor():
    global _PREPROCESSOR
    if _PREPROCESSOR is None and os.path.exists(PREPROCESSOR_PATH):
        _PREPROCESSOR = joblib.load(PREPROCESSOR_PATH)
    return _PREPROCESSOR


def get_fraud_prob_threshold():
    env_val = os.environ.get("FRAUD_PROB_THRESHOLD")
    if env_val is not None:
        try:
            return float(env_val)
        except ValueError:
            pass
    if os.path.exists(THRESHOLD_PATH):
        try:
            with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return float(data.get("threshold", DEFAULT_FRAUD_PROB_THRESHOLD))
        except (json.JSONDecodeError, OSError):
            pass
    return DEFAULT_FRAUD_PROB_THRESHOLD


def _load_model(input_dim):
    global _MODEL, _MODEL_INPUT_DIM
    if not os.path.exists(MODEL_PATH):
        return None
    if _MODEL is None or _MODEL_INPUT_DIM != input_dim:
        model = FraudNet(input_dim=input_dim)
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()
        _MODEL = model
        _MODEL_INPUT_DIM = input_dim
    return _MODEL


def _add_model_scores(df):
    if df is None or df.empty:
        return df

    preprocessor = _load_preprocessor()
    if preprocessor is None:
        print("#model scoring skipped: missing preprocessor")
        return df

    if not os.path.exists(MODEL_PATH):
        print("#model scoring skipped: missing model weights")
        return df

    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], errors="coerce")
    work["hour"] = work["time"].dt.hour
    work["dayofweek"] = work["time"].dt.dayofweek
    work["day"] = work["time"].dt.day

    if "user_total_deposit" not in work.columns or "user_total_withdrawal" not in work.columns:
        tx = work[work["type"] == "transaction"]
        if len(tx) and "amount" in work.columns and "txn_type" in work.columns:
            user_deposit = tx.loc[tx["txn_type"] == "CASH_IN"].groupby("user_id")["amount"].sum()
            user_withdrawal = tx.loc[
                tx["txn_type"].isin(["CASH_OUT", "TRANSFER", "PAYMENT"])
            ].groupby("user_id")["amount"].sum()
            work["user_total_deposit"] = work["user_id"].map(user_deposit).fillna(0).astype(float)
            work["user_total_withdrawal"] = work["user_id"].map(user_withdrawal).fillna(0).astype(float)
        else:
            work["user_total_deposit"] = 0.0
            work["user_total_withdrawal"] = 0.0

    x = work.drop(columns=["is_fraud", "risk_score", "time"], errors="ignore")
    x_proc = preprocessor.transform(x)
    x_dense = x_proc.toarray() if hasattr(x_proc, "toarray") else x_proc

    model = _load_model(input_dim=x_dense.shape[1])
    if model is None:
        print("#model scoring skipped: model load failed")
        return df

    with torch.no_grad():
        x_tensor = torch.tensor(x_dense, dtype=torch.float32)
        fraud_logits, risk_pred = model(x_tensor)
        fraud_prob = torch.sigmoid(fraud_logits).cpu().numpy()
        risk_pred_np = risk_pred.cpu().numpy()

    df = df.copy()
    df["fraud_probability"] = fraud_prob.astype(float)
    df["model_risk_score"] = risk_pred_np.astype(float)
    return df


def process_flagged_cases(flagged_df, generate_explanations=True, save_every=None, output_path=None):
    global _llm_explanation_call_count
    _llm_explanation_call_count = 0
    """
    Build prioritized alerts from event stream.
    Priority and displayed risk_score are derived from model_risk_score when available.
    Falls back to fraud_probability (0–100 scale), then to normalized rule-based risk_score.
    """
    print(f"[DEBUG] process_flagged_cases: entry generate_explanations={generate_explanations} output_path={output_path}")
    print(f"#processing {len(flagged_df)} events...")
    df = flagged_df.copy()

    if "model_risk_score" in df.columns and len(df) > 0:
        min_score = pd.to_numeric(df["model_risk_score"], errors="coerce").min()
        max_score = pd.to_numeric(df["model_risk_score"], errors="coerce").max()
        span = (max_score - min_score) if pd.notna(max_score) and pd.notna(min_score) else 0
        if span:
            df["model_risk_score_0_100"] = ((df["model_risk_score"] - min_score) / span) * 100
        else:
            df["model_risk_score_0_100"] = 0

    if "fraud_probability" not in df.columns:
        mx = df["risk_score"].max() if len(df) > 0 and "risk_score" in df.columns else 1
        df["fraud_probability"] = (df["risk_score"] / mx) if mx else 0

    if "model_risk_score_0_100" in df.columns:
        df["_score_0_100"] = df["model_risk_score_0_100"].fillna(100 * df["fraud_probability"])
    else:
        df["_score_0_100"] = 100 * df["fraud_probability"]

    prob_threshold = get_fraud_prob_threshold()
    if "fraud_probability" in df.columns:
        flagged = df[df["fraud_probability"].astype(float) >= prob_threshold]
        print(f"#flagged {len(flagged)} events (fraud_probability >= {prob_threshold})")
    else:
        flagged = df[df["_score_0_100"] >= RISK_SCORE_THRESHOLD]
        print(f"#flagged {len(flagged)} events (fallback: risk score >= {RISK_SCORE_THRESHOLD})")

    # Build event_alerts without LLM first (saves API for events outside top N cases)
    event_alerts = []
    for idx, case in flagged.iterrows():
        prob = float(case.get("fraud_probability", 0))
        score_0_100 = case.get("_score_0_100")
        if score_0_100 is not None and not (isinstance(score_0_100, float) and pd.isna(score_0_100)):
            score_0_100 = float(score_0_100)
        else:
            model_score = case.get("model_risk_score_0_100")
            score_0_100 = float(model_score) if model_score is not None else 100 * prob
        score_0_100 = round(min(100, max(0, score_0_100)), 1)
        priority = determine_alert_priority(score_0_100)
        raw_risk = case.get("risk_score", 0)
        try:
            raw_risk = float(raw_risk)
        except (TypeError, ValueError):
            raw_risk = None

        event_alerts.append({
            "user_id": case["user_id"],
            "event_type": case["type"],
            "priority": priority,
            "risk_score": score_0_100,
            "original_risk_score": raw_risk,
            "fraud_probability": prob,
            "model_risk_score": case.get("model_risk_score"),
            "explanation": None,
            "timestamp": datetime.now().isoformat(),
            "event_time": case.get("time"),
            "amount": case.get("amount"),
            "transaction_type": case.get("txn_type"),
            "activity_action": case.get("activity_action"),
        })

    cases = _group_events_into_cases(event_alerts)
    cases = sort_cases_for_dashboard(cases)
    n_before_slice = len(cases)
    cases = cases[:MAX_CASES_DASHBOARD]
    n_after_slice = len(cases)
    print(f"[DEBUG] process_flagged_cases: event_alerts={len(event_alerts)}, cases_before_slice={n_before_slice}, cases_after_slice={n_after_slice}, MAX={MAX_CASES_DASHBOARD}")

    if generate_explanations:
        for case_idx, case in enumerate(cases):
            events = case.get("events", []) or []
            print(f"[DEBUG] process_flagged_cases: case {case_idx + 1}/{len(cases)} user_id={case.get('user_id')} events={len(events)} (1 LLM call per case)")
            case_explanation = None
            if events:
                ev_for_llm = {**events[0], "type": events[0].get("event_type", "event")}
                case_explanation = generate_llm_explanation(ev_for_llm)
            fallback = case.get("explanation") or f"{len(events)} flagged event(s) for this user."
            case["explanation"] = case_explanation or fallback
            for ev in events:
                ev["explanation"] = case["explanation"]

    if output_path:
        save_alerts_for_dashboard(cases, output_path)
    print(f"[DEBUG] process_flagged_cases: done. returning {len(cases)} cases. total LLM explanation calls so far={_llm_explanation_call_count}")
    print(f"#generated {len(cases)} cases (top {MAX_CASES_DASHBOARD} of {len(event_alerts)} flagged events)")
    return cases


def generate_llm_explanation(case):
    global _llm_explanation_call_count
    _llm_explanation_call_count += 1
    user_id = case.get("user_id", "unknown")
    event_type = case.get("type", "event")
    print(f"[DEBUG] generate_llm_explanation call #{_llm_explanation_call_count} user_id={user_id} event_type={event_type}")
    try:
        prob = case.get("fraud_probability")
        if prob is None and "risk_score" in case:
            mx = 100
            prob = min(1.0, float(case.get("risk_score", 0)) / mx)
        if prob is not None:
            p = float(prob)
            risk_band = "very high" if p >= 0.8 else "high" if p >= 0.5 else "elevated"
        else:
            risk_band = "elevated"
        if event_type == "transaction":
            event_details = f"Transaction: user={user_id}, amount=${case.get('amount', 0):,.2f}, type={case.get('txn_type', 'N/A')}, model risk={risk_band}."
        else:
            event_details = f"Activity: user={user_id}, action={case.get('activity_action', 'N/A')}, model risk={risk_band}."

        prompt = f"""You are a fraud analyst. This event was flagged by a fraud detection model.

{event_details}

Write exactly one short sentence explaining why this action could be suspicious. Focus on the behavioral reason (e.g. account takeover, limit abuse, session hijack). Do not mention probability or percentage."""
        logger.info("LLM explanation: start user_id=%s event_type=%s prompt_len=%d", user_id, event_type, len(prompt))
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.5),
        )
        text = (response.text or "").strip() or _fallback_explanation(case)
        logger.info("LLM explanation: done user_id=%s response_len=%d", user_id, len(text))
        return text
    except Exception as e:
        logger.exception("LLM explanation: failed user_id=%s event_type=%s error=%s", user_id, event_type, e)
        return _fallback_explanation(case)


def _fallback_explanation(case):
    #fallback if LLM fails.
    action = case.get("activity_action") or case.get("txn_type") or "event"
    return f"Flagged {action} event. Manual review recommended."


def generate_llm_report_summary(case):
    #used by report_engine.generate_human_report().
    case_id = case.get("case_id", "?")
    user_id = case.get("user_id", "unknown")
    try:
        flags_text = "\n".join(f"- {f}" for f in case.get("flags", []))
        timeline_text = "\n".join(f"- {e}" for e in case.get("timeline", []))
        profile = case.get("profile", {})
        activity = case.get("activity", {})
        prompt = f"""You are a senior fraud investigator. You are assisting another investigator.

Summarize this investigation case in 2–3 short paragraphs, then list:
- 3–7 bullet points for KEY RISK SIGNALS
- 3–5 bullet points for RECOMMENDED NEXT STEPS

Use clear, concise language. The bullets must be actionable (things an investigator can do).
IMPORTANT: Write in PLAIN TEXT only. Do NOT use markdown formatting (like **bold** or *italics*). Do NOT use asterisks (*) for bolding.

Case: {case.get('case_id')} | User: {case.get('user_id')} | Risk: {case.get('risk_level')} (score {case.get('risk_score')})

Profile: income RM{profile.get('declared_income')}, occupation {profile.get('occupation')}, account age {profile.get('account_age_days')} days.

Activity: deposit RM{activity.get('total_deposit')}, withdrawal RM{activity.get('total_withdrawal')}.

Flagged indicators:
{flags_text or '- None listed'}

Timeline:
{timeline_text or '- None'}

Now respond in this structure:

SUMMARY:
<2–3 short paragraphs>

KEY RISK SIGNALS:
- <bullet 1>
- <bullet 2>
...

RECOMMENDATIONS:
- <bullet 1>
- <bullet 2>
...
"""
        logger.info("LLM report summary: start case_id=%s user_id=%s prompt_len=%d", case_id, user_id, len(prompt))
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.4),
        )
        text = (response.text or "").strip() or _fallback_report_summary(case)
        logger.info("LLM report summary: done case_id=%s user_id=%s response_len=%d", case_id, user_id, len(text))
        return text
    except Exception as e:
        logger.exception("LLM report summary: failed case_id=%s user_id=%s error=%s", case_id, user_id, e)
        return _fallback_report_summary(case)


def _fallback_report_summary(case):
    #fallback if LLM fails for report
    parts = [
        f"Report for Case {case.get('case_id')}. User {case.get('user_id')} assessed as {case.get('risk_level')} risk (score {case.get('risk_score')}).",
        f"Profile: declared income RM{case.get('profile', {}).get('declared_income')}, account age {case.get('profile', {}).get('account_age_days')} days.",
        f"Activity: deposit RM{case.get('activity', {}).get('total_deposit')}, withdrawal RM{case.get('activity', {}).get('total_withdrawal')}.",
        "Flagged: " + "; ".join(case.get("flags", [])) if case.get("flags") else "",
    ]
    return "\n\n".join(p for p in parts if p)


def determine_alert_priority(risk_score):
    # determine alert priority from  risk score
    try:
        s = float(risk_score)
    except (TypeError, ValueError):
        return "low"
    if s >= 90:
        return "critical"
    if s >= 75:
        return "high"
    if s >= 60:
        return "medium"
    return "low"

def _group_events_into_cases(event_alerts):
    #group together per event alerts by user_id. One case per user with events[] and their relevant fields.
    from collections import defaultdict
    import math
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    by_user = defaultdict(list)
    for ev in event_alerts:
        by_user[ev["user_id"]].append(ev)

    cases = []
    for user_id, events in by_user.items():
        #case priority worst (min) priority order
        priorities = [e["priority"] for e in events]
        worst_order = min(priority_order.get(p, 4) for p in priorities)
        priority = next(p for p, o in priority_order.items() if o == worst_order) if worst_order < 4 else "low"
        risk_score = max((e.get("risk_score") or 0) for e in events)
        amount_at_risk = 0
        for e in events:
            if e.get("event_type") == "transaction":
                amt = e.get("amount")
                if amt is not None and not (isinstance(amt, float) and math.isnan(amt)):
                    amount_at_risk += float(amt)

        explanations = [e.get("explanation") for e in events if e.get("explanation")]
        case_explanation = (explanations[0] if explanations else None) or f"{len(events)} flagged event(s) for this user."
        cases.append({
            "case_id": f"CASE_{user_id}",
            "user_id": user_id,
            "priority": priority,
            "risk_score": round(risk_score, 1),
            "amount_at_risk": round(amount_at_risk, 2),
            "event_count": len(events),
            "events": events,
            "explanation": case_explanation,
        })
    return cases


def sort_cases_for_dashboard(cases):
    #sort cases by priority then risk_score (highest first)
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    return sorted(cases, key=lambda x: (priority_order.get(x["priority"], 4), -x.get("risk_score", 0)))


def _enrich_cases_explanations(cases, filepath):
    print(f"[DEBUG] _enrich_cases_explanations: starting with {len(cases)} cases, filepath={filepath}")
    for case_idx, case in enumerate(cases):
        events = case.get("events", []) or []
        print(f"[DEBUG] _enrich_cases_explanations: case {case_idx + 1}/{len(cases)} user_id={case.get('user_id')} events={len(events)}")
        # One LLM call per case (first event only); reuse for all events in case to save API
        case_explanation = None
        for ev_idx, ev in enumerate(events):
            if ev.get("explanation"):
                case_explanation = ev["explanation"]
                print(f"[DEBUG] _enrich_cases_explanations: case {case_idx + 1} ev {ev_idx + 1} already has explanation, reusing for case")
                break
        if case_explanation is None and events:
            first_ev = events[0]
            ev_for_llm = {**first_ev, "type": first_ev.get("event_type", "event")}
            case_explanation = generate_llm_explanation(ev_for_llm)
        fallback = case.get("explanation") or f"{len(events)} flagged event(s) for this user."
        case["explanation"] = case_explanation or fallback
        for ev in events:
            if not ev.get("explanation"):
                ev["explanation"] = case["explanation"]
    print(f"[DEBUG] _enrich_cases_explanations: done. total LLM explanation calls so far={_llm_explanation_call_count}. Saving to {filepath}")
    save_alerts_for_dashboard(cases, filepath)


def enrich_all_cases_explanations(data, filepath):
    cases = data.get("cases", [])
    print(f"[DEBUG] enrich_all_cases_explanations: data has {len(cases)} cases, MAX_CASES_DASHBOARD={MAX_CASES_DASHBOARD}, filepath={filepath}")
    if not cases:
        return data
    # Only enrich top N to avoid runaway LLM usage (e.g. old file with many cases)
    cases_to_enrich = cases[:MAX_CASES_DASHBOARD]
    print(f"[DEBUG] enrich_all_cases_explanations: will enrich {len(cases_to_enrich)} cases (sliced from {len(cases)})")
    _enrich_cases_explanations(cases_to_enrich, filepath)
    print(f"[DEBUG] enrich_all_cases_explanations: done. total LLM explanation calls so far={_llm_explanation_call_count}")
    logger.info("enrich_all_cases_explanations: filled explanations for %d cases (of %d total)", len(cases_to_enrich), len(cases))
    data["cases"] = cases_to_enrich
    return data


def save_alerts_for_dashboard(cases, filepath="data/prioritized_alerts.json"):
    #save cases (one per user) for dashboard.
    import math

    def clean_value(value):
        if value is None:
            return None
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return 0
        return value

    def clean_obj(obj):
        if isinstance(obj, dict):
            return {k: clean_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean_obj(i) for i in obj]
        return clean_value(obj)

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    cleaned_cases = [clean_obj(c) for c in cases]
    total_flagged_events = sum(c.get("event_count", 0) for c in cleaned_cases)
    total_amount_at_risk = sum(c.get("amount_at_risk") or 0 for c in cleaned_cases)

    dashboard_data = {
        "metadata": {
            "total_cases": len(cleaned_cases),
            "total_flagged_events": total_flagged_events,
            "generated_at": datetime.now().isoformat(),
            "priority_breakdown": {
                "critical": len([c for c in cleaned_cases if c.get("priority") == "critical"]),
                "high": len([c for c in cleaned_cases if c.get("priority") == "high"]),
                "medium": len([c for c in cleaned_cases if c.get("priority") == "medium"]),
                "low": len([c for c in cleaned_cases if c.get("priority") == "low"]),
            },
            "total_amount_at_risk": round(total_amount_at_risk, 2),
        },
        "cases": cleaned_cases,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(dashboard_data, f, indent=2, ensure_ascii=False)

    print(f"#saved {len(cleaned_cases)} cases ({total_flagged_events} events) to {filepath}")
    return dashboard_data

def process_event_stream(csv_filepath, output_path=None, generate_explanations=True, save_every=None):
    #Load event stream csv file and produce prioritized alerts.
    print(f"#loading event stream from {csv_filepath}")
    try:
        df = pd.read_csv(csv_filepath)
        df = _add_model_scores(df)
        n_tx = (df["type"] == "transaction").sum() if "type" in df.columns else 0
        n_act = (df["type"] == "activity").sum() if "type" in df.columns else 0
        print(f"#loaded {len(df)} events ({n_tx} transactions, {n_act} activities)")
        return process_flagged_cases(
            df,
            generate_explanations=generate_explanations,
            save_every=save_every,
            output_path=output_path,
        )
    except Exception as e:
        print(f"#error loading event stream: {e}")
        return []