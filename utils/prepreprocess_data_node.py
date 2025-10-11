import os
import argparse
import pandas as pd
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in_xlsx', default='dataset.xlsx', help='Input Excel file')
    ap.add_argument('--sheet', default=0, help='Form name or index, default is form 0')
    ap.add_argument('--id_col', default='id', help='Node ID column name (0..N-1)')
    ap.add_argument('--out_dir', default='data/microservice', help='output directory')
    args = ap.parse_args()

    onehot_header = ["Namespace","MirrorID","ImageSource","Labels","ServiceType","DataProcessingType","LanguageType","FrameworkType","PortType","PortNumber",
                     "NetworkRole","HostIP","EgressRule","PrivilegeLevel","RCEID","EscapeID","UserInteraction","AccessControlType"]
    num_header    = ["RunAsUser","PrivilegedContainer","TokenMounted","HostMounted",
                     "SecretsAccess","VulnerabilityCount","MaxSS","AttackCost","RequestThroughput","ResponseTime","APICallFrequency"]

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Read from Excel
    df = pd.read_excel(args.in_xlsx, sheet_name=args.sheet, engine='openpyxl')
    df = df.fillna(0)

    # 2) Check if IDs are consecutive
    assert args.id_col in df.columns, f"Missing ID column: {args.id_col}"
    ids = df[args.id_col].values
    N = len(ids)
    assert set(ids) == set(range(N)), f"IDs must be consecutive integers from 0..{N-1}, currently out of sync: min={ids.min()}, max={ids.max()}, N={N}"

    # 3) Construct feature matrix
    X = [[] for _ in range(N)]

    # One-hot features
    for col in onehot_header:
        uniq = list(pd.unique(df[col]))
        lookup = {v:i for i,v in enumerate(uniq)}
        for nid in range(N):
            val = df.loc[df[args.id_col]==nid, col].iloc[0]
            idx = lookup.get(val, None)
            X[nid].extend([1 if j==idx else 0 for j in range(len(uniq))])

    # Numerical features
    for nid in range(N):
        for col in num_header:
            X[nid].append(df.loc[df[args.id_col]==nid, col].iloc[0])

    X = np.asarray(X, dtype=np.float32)

    # 4) Save as .npy
    out_path = os.path.join(args.out_dir, 'ml_microservice_node.npy')
    np.save(out_path, X)
    print('Save completed:', out_path, X.shape)

if __name__ == '__main__':
    main()
