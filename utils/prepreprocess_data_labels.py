# prepreprocess_data_labels.py
# 功能：
#   - 规范 ../data/microservice/labels.csv（支持 id/node_id）
#   - 按 ts 切分为 labels_train/val/test.csv
#   - 提供 load_label_splits(..., as_torch=True/False) 读取并按 ts 分组（可返回 torch 张量）

import os
import pandas as pd
from typing import Dict, Tuple, List, Any
# 原始 Excel 文件路径
import pandas as pd

#xls_path = "../data/microservice/labels.xls"
#csv_path = "../data/microservice/labels.csv"

#df = pd.read_excel(xls_path, engine="xlrd")
#df = df.dropna(how="all")
#df.to_csv(csv_path, index=False)
#print(f"[Conversion completed] {xls_path} -> {csv_path}, total {len(df)} rows")

# -----------------------------
# Original total label file path & default time segmentation
# -----------------------------
LABELS_PATH = "../data/microservice/labels.csv"
OUT_DIR = os.path.dirname(LABELS_PATH)

DEFAULT_TRAIN_TS = {0, 1, 2, 3}
DEFAULT_VAL_TS   = {4, 5}
DEFAULT_TEST_TS  = {6, 7, 8, 9}


def _normalize_labels_csv(labels_path: str) -> pd.DataFrame:
    """Read labels.csv and unify it into three columns: node_id, ts, label; convert it to numeric form and perform basic verification. """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"{labels_path} not found")

    df = pd.read_csv(labels_path)
    cols_lower = {c.lower(): c for c in df.columns}
    if "id" in cols_lower:
        df = df.rename(columns={cols_lower["id"]: "node_id"})
    elif "node_id" in cols_lower:
        df = df.rename(columns={cols_lower["node_id"]: "node_id"})
    else:
        raise ValueError("labels.csv needs to contain a column 'id' or 'node_id'")


    if "ts" not in df.columns:
        if "ts" in cols_lower:
            df = df.rename(columns={cols_lower["ts"]: "ts"})
    if "label" not in df.columns:
        if "label" in cols_lower:
            df = df.rename(columns={cols_lower["label"]: "label"})

    need = {"node_id", "ts", "label"}
    if not need.issubset(df.columns):
        raise ValueError(f"labels.csv must contain columns: {need}, current columns: {list(df.columns)}")

    # Keep only three columns and clean them
    df = df[["node_id", "ts", "label"]].copy()
    for c in ["node_id", "ts", "label"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["node_id", "ts", "label"]).astype({"node_id": int, "ts": int, "label": int})

    bad = set(df["label"].unique()) - {0, 1}
    df = df.sort_values(["ts", "node_id"]).drop_duplicates(subset=["node_id", "ts"], keep="last").reset_index(drop=True)
    return df


def split_labels_by_ts(labels_path: str = LABELS_PATH,
                       out_dir: str = OUT_DIR,
                       train_ts=DEFAULT_TRAIN_TS,
                       val_ts=DEFAULT_VAL_TS,
                       test_ts=DEFAULT_TEST_TS,
                       keep_split_tag: bool = True) -> Dict[str, int]:
    """Split the total labels into three CSV files: train/val/test; return the number of samples in each file."""
    os.makedirs(out_dir, exist_ok=True)
    df = _normalize_labels_csv(labels_path)

    train_df = df[df["ts"].isin(train_ts)].copy()
    val_df   = df[df["ts"].isin(val_ts)].copy()
    test_df  = df[df["ts"].isin(test_ts)].copy()

    train_df.to_csv(os.path.join(out_dir, "labels_train.csv"), index=False)
    val_df.to_csv(os.path.join(out_dir, "labels_val.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, "labels_test.csv"), index=False)

    if keep_split_tag:
        df_split = df.copy()
        df_split["split"] = "ignore"
        df_split.loc[df_split["ts"].isin(train_ts), "split"] = "train"
        df_split.loc[df_split["ts"].isin(val_ts),   "split"] = "val"
        df_split.loc[df_split["ts"].isin(test_ts),  "split"] = "test"
        df_split.to_csv(os.path.join(out_dir, "labels_with_split.csv"), index=False)

    return {
        "train_rows": len(train_df),
        "val_rows":   len(val_df),
        "test_rows":  len(test_df),
    }


def _load_one_split(path: str, as_torch: bool = False, device: str = "cpu") -> Dict[int, Any]:
    """Take a single split (train/val/test) CSV, grouped by ts.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")

    df = pd.read_csv(path)
    need = {"node_id", "ts", "label"}


    df = df.sort_values(["ts", "node_id"]).reset_index(drop=True)
    groups = {}
    if as_torch:
        # Delay importing torch to avoid mandatory dependencies in pure preprocessing environments
        import torch
        for ts, g in df.groupby("ts"):
            nids = torch.tensor(g["node_id"].values, dtype=torch.long, device=device)
            labs = torch.tensor(g["label"].values,   dtype=torch.long, device=device)
            groups[int(ts)] = (nids, labs)
    else:
        for ts, g in df.groupby("ts"):
            groups[int(ts)] = g.copy()

    return groups


def load_label_splits(data_dir: str = OUT_DIR,
                      as_torch: bool = False,
                      device: str = "cpu") -> Tuple[Dict[int, Any], Dict[int, Any], Dict[int, Any],
                                                     List[int], List[int], List[int]]:
    """Load the train/val/test triplets and group them by ts.
    """
    train_p = os.path.join(data_dir, "labels_train.csv")
    val_p   = os.path.join(data_dir, "labels_val.csv")
    test_p  = os.path.join(data_dir, "labels_test.csv")

    train_by_ts = _load_one_split(train_p, as_torch=as_torch, device=device)
    val_by_ts   = _load_one_split(val_p,   as_torch=as_torch, device=device)
    test_by_ts  = _load_one_split(test_p,  as_torch=as_torch, device=device)

    train_ts_list = sorted(train_by_ts.keys())
    val_ts_list   = sorted(val_by_ts.keys())
    test_ts_list  = sorted(test_by_ts.keys())

    return train_by_ts, val_by_ts, test_by_ts, train_ts_list, val_ts_list, test_ts_list


# -----------------------------
# -----------------------------
if __name__ == "__main__":
    info = split_labels_by_ts(
        labels_path=LABELS_PATH,
        out_dir=OUT_DIR,
        train_ts=DEFAULT_TRAIN_TS,
        val_ts=DEFAULT_VAL_TS,
        test_ts=DEFAULT_TEST_TS,
        keep_split_tag=True
    )
    print(f"[Segmentation completed] train={info['train_rows']}  val={info['val_rows']}  test={info['test_rows']}")

    tr, va, te, trs, vas, tes = load_label_splits(OUT_DIR, as_torch=False)
    print("[groups] train ts:", trs, "val ts:", vas, "test ts:", tes)

    try:
        tr_t, va_t, te_t, trs_t, vas_t, tes_t = load_label_splits(OUT_DIR, as_torch=True, device="cpu")

        if len(trs_t) > 0:
            ts0 = trs_t[0]
            nids, labs = tr_t[ts0]
            print(f"[torch] train ts={ts0}: nodes={nids.shape}, labels={labs.shape}")
    except Exception as e:
        print("[Tip] Torch reading is not demonstrated:", e)
