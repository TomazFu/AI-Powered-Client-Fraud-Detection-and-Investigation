import os
import pandas as pd
import networkx as nx

EVENT_STREAM_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "data", "fraud_event_stream.csv")
)


def load_event_stream() -> pd.DataFrame:
    # Load fraud_event_stream.csv
    if not os.path.exists(EVENT_STREAM_PATH):
        return pd.DataFrame()
    return pd.read_csv(EVENT_STREAM_PATH)


def get_case_data(user_id: str):
    # Fetch case data for user_id
    df = load_event_stream()
    if df.empty:
        return None
    user_rows = df[df["user_id"] == user_id]
    if user_rows.empty:
        return None

    first = user_rows.iloc[0]
    profile = {
        "user_id": user_id,
        "name": user_id,
        "risk_score": float(user_rows["risk_score"].max()) if "risk_score" in user_rows.columns else 0,
        "home_country": str(first.get("home_country", "") or ""),
        "declared_income_monthly": int(first.get("declared_income_monthly") or 0),
    }

    tx = user_rows[user_rows["type"] == "transaction"]
    transactions = []
    for _, row in tx.iterrows():
        d = row.to_dict()
        d["timestamp"] = d.get("time")
        transactions.append(d)

    act = user_rows[user_rows["type"] == "activity"]
    activities = []
    for _, row in act.iterrows():
        d = row.to_dict()
        d["timestamp"] = d.get("time")
        d["ip_addr"] = None
        d["location"] = d.get("country", "")
        activities.append(d)

    return {"profile": profile, "transactions": transactions, "activities": activities}


def merge_activity_timeline(case_data) -> list:
    # Merge transactions and activities into one
    timeline = []
    for txn in case_data["transactions"]:
        timeline.append({"type": "transaction", "time": txn.get("timestamp") or txn.get("time"), "details": txn})
    for act in case_data["activities"]:
        timeline.append({"type": "activity", "time": act.get("timestamp") or act.get("time"), "details": act})
    if not timeline:
        return []
    out = pd.DataFrame(timeline)
    out["time"] = pd.to_datetime(out["time"], errors="coerce")
    out = out.sort_values(by="time", ascending=False)
    return out.to_dict(orient="records")


def find_linked_accounts(user_id: str, case_data: dict) -> list:
    # Find other users sharing the same device_id
    df = load_event_stream()
    if df.empty:
        return []
    activities = df[df["type"] == "activity"]
    sus_device_ids = {str(d.get("device_id")) for d in case_data["activities"] if d.get("device_id")}
    if not sus_device_ids:
        return []

    linked = []
    for _, row in activities.iterrows():
        if row["user_id"] == user_id:
            continue
        if row.get("device_id") in sus_device_ids:
            linked.append({"user_id": row["user_id"], "reason": "SHARED_DEVICE", "artifact": row["device_id"]})
    return list({x["user_id"]: x for x in linked}.values())


def build_linked_accounts_graph(focal_user_id: str, linked_accounts: list) -> nx.Graph:
    G = nx.Graph()
    G.add_node(focal_user_id, is_focal=True)
    for acc in linked_accounts:
        uid = acc.get("user_id")
        if not uid:
            continue
        G.add_node(uid, is_focal=False)
        G.add_edge(
            focal_user_id,
            uid,
            reason=acc.get("reason", ""),
            artifact=str(acc.get("artifact", "")),
        )
    return G


def graph_to_json(G: nx.Graph) -> dict:
    nodes = []
    for n in G.nodes():
        nodes.append({
            "id": n,
            "label": str(n),
            "is_focal": G.nodes[n].get("is_focal", False),
        })
    edges = []
    for u, v, data in G.edges(data=True):
        edges.append({
            "from": u,
            "to": v,
            "reason": data.get("reason", ""),
            "artifact": str(data.get("artifact", "")),
        })
    return {"nodes": nodes, "edges": edges}
