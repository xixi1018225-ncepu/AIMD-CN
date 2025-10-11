import os
import numpy as np
import pandas as pd

out_dir = "../data/microservice"
os.makedirs(out_dir, exist_ok=True)

# ========= 0) Generate all zero edge features =========
M = 1673  # idx 0..1672
edge_out_path = os.path.join(out_dir, "ml_microservice_edge.npy")
np.save(edge_out_path, np.zeros((M, 1), dtype=np.float32))
print("Save completed:", edge_out_path, (M, 1))

# ========= Automatically read xls/xlsx =========
def read_excel_auto(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xls":
        return pd.read_excel(path, engine="xlrd")
    elif ext == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError("Only .xls or .xlsx are supported:{}".format(path))

# ========= 1) ml_microservice.xls/.xlsx -> ml_microservice.csv =========
ms_xls = None
for cand in ["ml_microservice.xlsx", "ml_microservice.xls"]:
    p = os.path.join(out_dir, cand)
    if os.path.exists(p):
        ms_xls = p
        break

ms_csv = os.path.join(out_dir, "ml_microservice.csv")

if ms_xls is None:
    print("ml_microservice.xls/.xlsx not found, skipping event stream conversion. Expected path:", os.path.join(out_dir, "ml_microservice.[xls|xlsx]"))
else:
    df_ms = read_excel_auto(ms_xls)
    df_ms.to_csv(ms_csv, index=False, header=False)
    print(f"Transformed event stream: {ms_xls} -> {ms_csv}, shape {df_ms.shape}")

# ========= 2) labels.xls/.xlsx -> labels.csv =========
labels_xls = None
for cand in ["labels.xlsx", "labels.xls"]:
    p = os.path.join(out_dir, cand)
    if os.path.exists(p):
        labels_xls = p
        break

labels_csv = os.path.join(out_dir, "labels.csv")

if labels_xls is None:
    print("Labels.xls/.xlsx not found, skipping label conversion. Expected path:", os.path.join(out_dir, "labels.[xls|xlsx]"))
else:
    df_lab = read_excel_auto(labels_xls)
    df_lab = df_lab.dropna(how="all").dropna(axis=1, how="all")
    if df_lab.shape[1] < 3:
        raise ValueError(f"labels requires at least 3 columns (id, ts, label), the current number of columns = {df_lab.shape[1]}")

    df_lab = df_lab.iloc[:, :3].copy()
    df_lab.columns = ["id", "ts", "label"]

    # Convert values and remove missing key columns
    df_lab["id"] = pd.to_numeric(df_lab["id"], errors="coerce")
    df_lab["ts"]      = pd.to_numeric(df_lab["ts"], errors="coerce")
    df_lab["label"]   = pd.to_numeric(df_lab["label"], errors="coerce")
    df_lab = df_lab.dropna(subset=["id", "ts", "label"])

    # Convert to int
    df_lab["id"] = df_lab["id"].astype(int)
    df_lab["ts"]      = df_lab["ts"].astype(int)
    df_lab["label"]   = df_lab["label"].astype(int)

    df_lab.to_csv(labels_csv, index=False)
    print(f"Converted labels: {labels_xls} -> {labels_csv}, shape {df_lab.shape}")
