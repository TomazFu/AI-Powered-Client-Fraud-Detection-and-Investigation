import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

SEED = 42

N_USERS = 50

# event counts
N_TX_EVENTS = 100
N_ACT_EVENTS = 200

# fraud distribution 
N_TX_FRAUD = 60
N_TX_NORMAL = N_TX_EVENTS - N_TX_FRAUD

# activity fraud ratio 
ACT_FRAUD_RATIO = 0.25  # 25% of activity events will be labeled as fraud

START_DATE = datetime(2024, 1, 1, 0, 0, 0)
DAYS_SPAN = 45

TXN_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN"]
TXN_TYPE_WEIGHTS = [0.35, 0.35, 0.20, 0.10]

ACT_ACTIONS = ["LOGIN", "UPDATE_LIMIT", "LOGOUT", "CREATE_ACC"]
ACT_ACTION_WEIGHTS = [0.40, 0.20, 0.30, 0.10]

BROWSERS = ["Chrome", "Safari", "Edge", "Firefox"]
COUNTRIES = ["MY", "SG", "TH", "ID", "VN", "PH", "CN", "HK", "IN", "AE", "RU", "IR"]
COUNTRY_WEIGHTS = [18, 9, 6, 6, 5, 5, 4, 3, 4, 3, 1, 1]

OUTPUT_DIR = "data"
OUTPUT_FILE = "fraud_event_stream.csv"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def weighted_choice(items, weights):
    return random.choices(items, weights=weights, k=1)[0]

def random_time_within_span():
    minutes = random.randint(0, DAYS_SPAN * 24 * 60)
    return START_DATE + timedelta(minutes=minutes)

def income_band(x: int) -> str:
    if x < 2000:
        return "Low"
    elif x < 7000:
        return "Mid"
    return "High"


def generate_users() -> pd.DataFrame:
    users = []
    for i in range(N_USERS):
        user_id = f"U{i:05d}"
        home_country = weighted_choice(COUNTRIES, COUNTRY_WEIGHTS)

        if home_country in ["SG", "HK", "AE"]:
            income = int(np.clip(np.random.normal(6500, 2500), 1500, 25000))
        elif home_country == "MY":
            income = int(np.clip(np.random.normal(4000, 2000), 1200, 20000))
        else:
            income = int(np.clip(np.random.normal(2500, 1500), 600, 15000))

        users.append({
            "user_id": user_id,
            "home_country": home_country,
            "declared_income_monthly": income
        })

    return pd.DataFrame(users)


def make_activity_event(users: pd.DataFrame, normal_devices, shared_devices, i: int) -> dict:
    u = users.sample(1, random_state=SEED + 10000 + i).iloc[0]
    uid = u["user_id"]
    home = u["home_country"]

    t = random_time_within_span()

    # mostly home country(MY)
    country = home if random.random() < 0.85 else random.choice(COUNTRIES)

    # vpn more likely when country changes
    vpn = 1 if (country != home and random.random() < 0.65) else (1 if random.random() < 0.05 else 0)

    # device sometimes shared risky device
    device_id = random.choice(shared_devices) if random.random() < 0.15 else random.choice(normal_devices)

    browser = weighted_choice(BROWSERS, [0.55, 0.20, 0.15, 0.10])

    activity_action = weighted_choice(ACT_ACTIONS, ACT_ACTION_WEIGHTS)

    # simple activity behaviour features 
    country_change_flag = int(country != home)
    new_device_flag = int(random.random() < 0.22)
    unique_devices_24h = int(np.clip(np.random.poisson(1), 0, 5))
    login_count_24h = int(np.random.poisson(2))
    vpn_recent_24h = int(vpn == 1 and random.random() < 0.75)

    # activity risk score 
    score = 0.0
    score += vpn * 25
    score += country_change_flag * 25
    score += (unique_devices_24h >= 2) * 10
    score += new_device_flag * 15
    score += (login_count_24h >= 5) * 10
    score += vpn_recent_24h * 5

    return {
        "user_id": uid,
        "time": t.strftime("%Y-%m-%d %H:%M:%S"),
        "type": "activity",

        "country": country,
        "home_country": home,
        "device_id": device_id,
        "browser": browser,
        "vpn": int(vpn),

        "activity_action": activity_action,

        # transaction-only fields -> null later
        "amount": None,
        "txn_type": None,
        "balance_before": None,
        "balance_after": None,

        # income fields -> null for activity
        "declared_income_monthly": None,
        "income_band": None,
        "amount_to_income_ratio": None,
        "income_mismatch_flag": None,
        "extreme_income_mismatch_flag": None,

        # window features
        "txn_count_1h": None,
        "txn_count_24h": None,
        "login_count_24h": login_count_24h,
        "unique_devices_24h": unique_devices_24h,
        "vpn_recent_24h": vpn_recent_24h,
        "new_device_flag": new_device_flag,
        "country_change_flag": country_change_flag,

        # unified score + label
        "risk_score": score,
        "is_fraud": None,
    }


def make_transaction_event(users: pd.DataFrame, normal_devices, shared_devices, i: int) -> dict:
    u = users.sample(1, random_state=SEED + i).iloc[0]
    uid = u["user_id"]
    home = u["home_country"]
    income = int(u["declared_income_monthly"])

    t = random_time_within_span()
    txn_type = weighted_choice(TXN_TYPES, TXN_TYPE_WEIGHTS)

    balance_before = float(np.clip(abs(np.random.normal(income * 1.5, income * 1.2)), 0, income * 40))
    base_amount = abs(np.random.normal(loc=income * 0.20, scale=income * 0.40))
    amount = float(np.clip(base_amount, 5, income * 8))

    if random.random() < 0.18:
        amount = float(np.clip(abs(np.random.normal(income * 2.8, income * 2.0)), 50, income * 20))

    if txn_type in ["CASH_OUT", "TRANSFER", "PAYMENT"]:
        balance_after = balance_before - amount
    else:
        balance_after = balance_before + amount

    # access context
    country = home if random.random() < 0.82 else random.choice(COUNTRIES)
    vpn = 1 if (country != home and random.random() < 0.60) else (1 if random.random() < 0.05 else 0)
    device_id = random.choice(shared_devices) if random.random() < 0.14 else random.choice(normal_devices)
    browser = weighted_choice(BROWSERS, [0.55, 0.20, 0.15, 0.10])

    # engineered
    amount_to_income_ratio = float(amount / (income + 1.0))
    income_mismatch_flag = int(amount > 2.5 * income)
    extreme_income_mismatch_flag = int(amount > 6.0 * income)

    amount_to_balance_ratio = float(amount / (balance_before + 1.0))
    cashout_flag = int(txn_type == "CASH_OUT")
    country_change_flag = int(country != home)

    # window features (synthetic)
    txn_count_1h = int(np.random.poisson(1))
    txn_count_24h = int(np.random.poisson(4))
    login_count_24h = int(np.random.poisson(2))
    unique_devices_24h = int(np.clip(np.random.poisson(1), 0, 5))
    vpn_recent_24h = int(vpn == 1 and random.random() < 0.75)
    new_device_flag = int(random.random() < 0.18)

    # risk score for labeling transactions
    score = 0.0
    score += income_mismatch_flag * 25
    score += extreme_income_mismatch_flag * 45
    score += vpn * 20
    score += country_change_flag * 20
    score += (unique_devices_24h >= 2) * 10
    score += (txn_count_1h >= 3) * 12
    score += (txn_count_24h >= 6) * 10
    score += cashout_flag * 8
    score += (amount_to_balance_ratio > 0.85) * 12
    score += (amount_to_income_ratio > 3.0) * 10
    score += (new_device_flag == 1) * 8

    return {
        "user_id": uid,
        "time": t.strftime("%Y-%m-%d %H:%M:%S"),
        "type": "transaction",

        "country": country,
        "home_country": home,
        "device_id": device_id,
        "browser": browser,
        "vpn": int(vpn),

        # activity-only field, null later
        "activity_action": None,

        "amount": round(amount, 2),
        "txn_type": txn_type,
        "balance_before": round(balance_before, 2),
        "balance_after": round(balance_after, 2),

        "declared_income_monthly": income,
        "income_band": income_band(income),
        "amount_to_income_ratio": round(amount_to_income_ratio, 6),
        "income_mismatch_flag": income_mismatch_flag,
        "extreme_income_mismatch_flag": extreme_income_mismatch_flag,

        "txn_count_1h": txn_count_1h,
        "txn_count_24h": txn_count_24h,
        "login_count_24h": login_count_24h,
        "unique_devices_24h": unique_devices_24h,
        "vpn_recent_24h": vpn_recent_24h,
        "new_device_flag": new_device_flag,
        "country_change_flag": country_change_flag,

        "risk_score": score,
        "is_fraud": None,
    }


def label_by_top_score(df: pd.DataFrame, label_count: int) -> pd.DataFrame:
    df = df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    df["is_fraud"] = 0
    df.loc[:label_count - 1, "is_fraud"] = 1
    return df


def main():
    set_seed(SEED)
    ensure_dir(OUTPUT_DIR)

    users = generate_users()

    normal_devices = [f"D{d:05d}" for d in range(250)]
    shared_devices = [f"SD{d:03d}" for d in range(25)]

    # Create transactions and activities
    tx_events = [make_transaction_event(users, normal_devices, shared_devices, i) for i in range(N_TX_EVENTS)]
    act_events = [make_activity_event(users, normal_devices, shared_devices, i) for i in range(N_ACT_EVENTS)]

    df_tx = pd.DataFrame(tx_events)
    df_act = pd.DataFrame(act_events)

    # Label transactions: EXACT N_TX_FRAUD
    df_tx = label_by_top_score(df_tx, N_TX_FRAUD)

    # Label activities by ratio
    act_fraud_count = int(round(len(df_act) * ACT_FRAUD_RATIO))
    df_act = label_by_top_score(df_act, act_fraud_count)

    # Combine
    df = pd.concat([df_tx, df_act], ignore_index=True)
    df = df.sort_values(["user_id", "time"]).reset_index(drop=True)

    tx = df[df["type"] == "transaction"]
    user_deposit = (
        tx.loc[tx["txn_type"] == "CASH_IN"]
        .groupby("user_id")["amount"]
        .sum()
    )
    user_withdrawal = (
        tx.loc[tx["txn_type"].isin(["CASH_OUT", "TRANSFER", "PAYMENT"])]
        .groupby("user_id")["amount"]
        .sum()
    )
    df["user_total_deposit"] = df["user_id"].map(user_deposit).fillna(0).astype(float)
    df["user_total_withdrawal"] = df["user_id"].map(user_withdrawal).fillna(0).astype(float)

    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    df.to_csv(out_path, index=False)
    

    print(f"[DONE] Saved -> {out_path}")
    print(f"Rows total: {len(df)}")
    print(f"Transactions fraud: {int((pd.to_numeric(df_tx['is_fraud'], errors='coerce')==1).sum())}/{len(df_tx)}")
    print(f"Activities fraud: {int((pd.to_numeric(df_act['is_fraud'], errors='coerce')==1).sum())}/{len(df_act)}")

TEXT_COLS = [
    "user_id",
    "time",
    "type",
    "country",
    "home_country",
    "device_id",
    "browser",
    "activity_action",
    "txn_type",
    "income_band"
]

NUMERIC_COLS = [
    "vpn",
    "amount",
    "balance_before",
    "balance_after",
    "declared_income_monthly",
    "amount_to_income_ratio",
    "income_mismatch_flag",
    "extreme_income_mismatch_flag",
    "txn_count_1h",
    "txn_count_24h",
    "login_count_24h",
    "unique_devices_24h",
    "vpn_recent_24h",
    "new_device_flag",
    "country_change_flag",
    "user_total_deposit",
    "user_total_withdrawal",
    "risk_score",
    "is_fraud",
]

if __name__ == "__main__":
    main()
