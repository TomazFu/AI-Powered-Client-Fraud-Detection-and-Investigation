import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error
)

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt

import joblib

df = pd.read_csv("data/fraud_event_stream.csv")

df["time"] = pd.to_datetime(df["time"])
df["hour"] = df["time"].dt.hour
df["dayofweek"] = df["time"].dt.dayofweek
df["day"] = df["time"].dt.day

y_fraud = df["is_fraud"].astype(float)
y_risk = df["risk_score"].astype(float)

drop_cols = ["is_fraud", "risk_score", "time"]
x = df.drop(columns=drop_cols)

cat_cols = ["user_id", "type", "country", "home_country", "device_id", "browser", "activity_action", "txn_type", "income_band"]
num_cols = [col for col in x.columns if col not in cat_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

x_train, x_val, y_fraud_train, y_fraud_val, y_risk_train, y_risk_val = train_test_split(
    x, y_fraud, y_risk, test_size=0.2, random_state=42
)

x_train_proc = preprocessor.fit_transform(x_train)
x_val_proc = preprocessor.transform(x_val)

class FraudDataset(Dataset):
    def __init__(self, X, y_fraud, y_risk):
        self.X = torch.tensor(X.toarray() if hasattr(X, "toarray") else X, dtype=torch.float32)
        self.y_fraud = torch.tensor(y_fraud.values, dtype=torch.float32)
        self.y_risk = torch.tensor(y_risk.values, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_fraud[idx], self.y_risk[idx]
    
train_ds = FraudDataset(x_train_proc, y_fraud_train, y_risk_train)
val_ds = FraudDataset(x_val_proc, y_fraud_val, y_risk_val)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

class FraudNet(nn.Module):
    def __init__(self, input_dim): # TODO: tune hyperparameters to best fit the project
        super(FraudNet, self).__init__()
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

pos_weight = torch.tensor([(y_fraud_train == 0).sum() / (y_fraud_train == 1).sum()], dtype=torch.float32)
bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
mse = nn.MSELoss()

model = FraudNet(input_dim=x_train_proc.shape[1])
optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
alpha = 0.3

# First simple validation check
model.eval()
with torch.no_grad():
    x_val_proc_tensor = torch.tensor(x_val_proc.toarray() if hasattr(x_val_proc, "toarray") else x_val_proc, dtype=torch.float32)
    fraud_logits, risk_pred = model(x_val_proc_tensor)
    fraud_prob = torch.sigmoid(fraud_logits)
    print("Model initialized successfully. Sample predictions shape:", fraud_prob.shape)

def evaluate(model,loader):
    model.eval()
    all_fraud_probs = []
    all_fraud_true = []
    all_risk_pred = []
    all_risk_true = []

    with torch.no_grad():
        for X_batch, y_fraud_batch, y_risk_batch in loader:
            fraud_logits, risk_pred = model(X_batch)
            fraud_prob = torch.sigmoid(fraud_logits)
            all_fraud_probs.extend(fraud_prob.cpu().numpy().tolist())
            all_fraud_true.extend(y_fraud_batch.cpu().numpy().tolist())
            all_risk_pred.extend(risk_pred.cpu().numpy().tolist())
            all_risk_true.extend(y_risk_batch.cpu().numpy().tolist())
    
    fraud_probs = np.array(all_fraud_probs)
    fraud_true = np.array(all_fraud_true)
    risk_pred = np.array(all_risk_pred)
    risk_true = np.array(all_risk_true)

    return fraud_probs, fraud_true, risk_pred, risk_true

def fraud_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    print(f"AUC: {auc:.4f}")
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")

    return {"auc": auc, "precision": precision, "recall": recall, "f1": f1}

def risk_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    print(f"RMSE: {rmse:.4f}, MAE: {mae:.4f}")

    return{"rmse": rmse, "mae": mae}

num_epochs = 30
best_auc = 0
history = {"train_loss": [], "val_auc": [], "val_rmse": []}
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for X_batch, y_fraud_batch, y_risk_batch in train_loader:
        optimiser.zero_grad()
        fraud_pred, risk_pred = model(X_batch)
        loss_fraud = bce(fraud_pred, y_fraud_batch)
        loss_risk = mse(risk_pred, y_risk_batch)
        loss = alpha * loss_fraud + (1 - alpha) * loss_risk
        loss.backward()
        optimiser.step()
        total_loss += loss.item()
    
    avg_train_loss = total_loss / len(train_loader)
    fraud_probs, fraud_true, risk_pred, risk_true = evaluate(model, val_loader)

    print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}")
    fraud_m = fraud_metrics(fraud_true, fraud_probs)
    risk_m = risk_metrics(risk_true, risk_pred)
    
    history["train_loss"].append(avg_train_loss)
    history["val_auc"].append(fraud_m["auc"])
    history["val_rmse"].append(risk_m["rmse"])

    if fraud_m["auc"] > best_auc:
        best_auc = fraud_m["auc"]
        torch.save(model.state_dict(), "data/best_fraud_model.pth")
        print("New best model saved with AUC: {:.4f}".format(best_auc))

model_loaded = FraudNet(input_dim=x_train_proc.shape[1])
model_loaded.load_state_dict(torch.load("data/best_fraud_model.pth"))
model_loaded.eval()

def predict_new(model, preprocessor, new_df):
    x_new = new_df.drop(columns=drop_cols, errors="ignore")
    x_new["hour"] = pd.to_datetime(new_df["time"]).dt.hour
    x_new["dayofweek"] = pd.to_datetime(new_df["time"]).dt.dayofweek
    x_new["day"] = pd.to_datetime(new_df["time"]).dt.day

    x_new_proc = preprocessor.transform(x_new)
    x_tensor = torch.tensor(x_new_proc.toarray() if hasattr(x_new_proc, "toarray") else x_new_proc, dtype=torch.float32)
    
    model.eval()
    with torch.no_grad():
        fraud_logits, risk_pred = model(x_tensor)
        fraud_prob = torch.sigmoid(fraud_logits).numpy()
    
    return fraud_prob, risk_pred.numpy()

precision_vals, recall_vals, thresholds = precision_recall_curve(fraud_true, fraud_probs)
target_recall = 0.8
idx = np.argmax(recall_vals >= target_recall)
optimal_threshold = float(thresholds[idx])
precision_at_threshold = float(precision_vals[idx])

print(f"Threshold for {target_recall*100:.0f}% recall: {optimal_threshold:.4f}")
print(f"Precision at this threshold: {precision_at_threshold:.4f}")

# Save for production (alert_service loads this)
threshold_path = os.path.join(os.path.dirname(__file__), "data", "fraud_prob_threshold.json")
os.makedirs(os.path.dirname(threshold_path), exist_ok=True)
with open(threshold_path, "w") as f:
    json.dump({
        "threshold": optimal_threshold,
        "target_recall": target_recall,
        "precision_at_threshold": precision_at_threshold,
    }, f, indent=2)
print(f"Saved threshold -> {threshold_path}")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history["train_loss"], label="Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history["val_auc"], label="Validation AUC")
plt.xlabel("Epoch")
plt.ylabel("AUC")
plt.legend()
plt.show()

joblib.dump(preprocessor, "data/fraud_preprocessor.joblib")
preprocessor = joblib.load("data/fraud_preprocessor.joblib")