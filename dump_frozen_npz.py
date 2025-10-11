# dump_frozen_npz.py
import os
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve

from utils.data_processing import get_data_node_classification
from utils.prepreprocess_data_labels import load_label_splits
from utils.utils import get_neighbor_finder
from model.tgn import TGN


def build_tgn(args, device, node_features, edge_features, train_data):
    num_nodes = int(node_features.shape[0])
    nf = get_neighbor_finder(train_data, uniform=True, max_node_idx=num_nodes - 1)
    return TGN(
        neighbor_finder=nf,
        node_features=node_features,
        edge_features=edge_features,
        device=device,
        n_layers=args.n_layer,
        n_heads=args.n_head,
        dropout=args.drop_out,
        use_memory=args.use_memory,
        message_dimension=100,
        memory_dimension=node_features.shape[1],
        memory_update_at_start=True,
        embedding_module_type="graph_attention",
        message_function="identity",
        aggregator_type="last",
        n_neighbors=args.n_degree,
        mean_time_shift_src=0.0, std_time_shift_src=1.0,
        mean_time_shift_dst=0.0, std_time_shift_dst=1.0,
        use_destination_embedding_in_message=False,
        use_source_embedding_in_message=False,
    ).to(device)


@torch.no_grad()
def get_node_embeddings_at_ts(tgn_model, node_ids_np, ts_int, n_neighbors):
    node_ids_np = np.asarray(node_ids_np, dtype=np.int32)
    ts_np = np.full_like(node_ids_np, fill_value=int(ts_int))
    z, _, _ = tgn_model.compute_temporal_embeddings(
        node_ids_np, node_ids_np, node_ids_np, ts_np, np.zeros_like(node_ids_np), n_neighbors
    )
    return z  # [B, D]


def make_pack(tgn, split_by_ts, ts_list, n_neighbors, node_feat_dim):
    Zs, Ys, NIDs, TSs = [], [], [], []
    for t in sorted(ts_list):
        nodes_t, labels_t = split_by_ts[int(t)]
        if nodes_t.numel() == 0:
            continue
        nids = nodes_t.detach().cpu().numpy().astype(np.int64)
        z = get_node_embeddings_at_ts(tgn, nids, int(t), n_neighbors)
        Zs.append(z.cpu().numpy())
        Ys.append(labels_t.detach().cpu().numpy().astype(np.int64))
        NIDs.append(nids)
        TSs.append(np.full_like(nids, int(t)))
    if not Zs:
        return (
            np.zeros((0, node_feat_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    return np.vstack(Zs), np.concatenate(Ys), np.concatenate(NIDs), np.concatenate(TSs)


def train_linear_on_val(decoder, val_Z, val_Y, device):
    decoder.train()
    X = torch.from_numpy(val_Z).to(device).float()
    y = torch.from_numpy(val_Y).to(device).long()
    opt = torch.optim.Adam(decoder.parameters(), lr=3e-4)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(decoder(X), y)
        loss.backward()
        opt.step()
    decoder.eval()


def temperature_scaling(val_logits, val_y_np, device):
    s = torch.nn.Parameter(torch.zeros(1, device=device))
    opt = torch.optim.Adam([s], lr=0.05)

    def get_Tpos():
        return torch.nn.functional.softplus(s) + 1e-3

    y = torch.from_numpy(val_y_np).long().to(device)
    for _ in range(200):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(val_logits / get_Tpos(), y)
        loss.backward()
        opt.step()
    return get_Tpos  # 返回闭包


def topk_unique_nodes(val_nodes, val_ts, val_labels, val_probs,
                      test_nodes, test_ts, test_labels, test_probs,
                      topk=40):
    """
Merge val/test; retrieve the record with the highest probability by node.
Return [(nid, t, prob, label, split), ...], sorted by prob in descending order.
    """
    best = {}  # nid -> (t, prob, label, split)

    # First traverse val
    for nid, t, y, p in zip(val_nodes, val_ts, val_labels, val_probs):
        nid = int(nid); t = int(t); y = int(y); p = float(p)
        if (nid not in best) or (p > best[nid][1]):
            best[nid] = (t, p, y, "val")

    # Then traverse test
    for nid, t, y, p in zip(test_nodes, test_ts, test_labels, test_probs):
        nid = int(nid); t = int(t); y = int(y); p = float(p)
        if (nid not in best) or (p > best[nid][1]):
            best[nid] = (t, p, y, "test")

    ranked = sorted([(nid,) + best[nid] for nid in best], key=lambda x: x[2], reverse=True)
    return ranked[:topk]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--data", default="microservice")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--prefix", default="run1")
    ap.add_argument("--out", default="frozen_eval_pack.npz")
    ap.add_argument("--n_degree", type=int, default=50)
    ap.add_argument("--n_head", type=int, default=2)
    ap.add_argument("--n_layer", type=int, default=1)
    ap.add_argument("--drop_out", type=float, default=0.1)
    ap.add_argument("--use_memory", action="store_true")
    ap.add_argument("--no_eval", action="store_true", help="只导出 npz，不做评估与Top-K")
    ap.add_argument("--topk", type=int, default=40)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    ckpt_path = f"./saved_models/{args.prefix}-{args.data}-nodecls.pth"
    assert os.path.exists(ckpt_path), f"checkpoint not found: {ckpt_path}"

    # 1) data
    full_data, node_features, edge_features, train_data, val_data, test_data = \
        get_data_node_classification(args.data, use_validation=True)

    # 2) TGN
    tgn = build_tgn(args, device, node_features, edge_features, train_data)
    ckpt = torch.load(ckpt_path, map_location=device)
    if "tgn_state_dict" in ckpt:
        tgn.load_state_dict(ckpt["tgn_state_dict"], strict=False)
    tgn.eval()

    # 3) Tag split
    data_dir = os.path.join("data", args.data)
    (train_by_ts, val_by_ts, test_by_ts,
     train_ts_list, val_ts_list, test_ts_list) = load_label_splits(
        data_dir=data_dir, as_torch=True, device=device
    )

    # 4) Calculate embedding and save npz
    val_Z, val_Y, val_NID, val_TS = make_pack(
        tgn, val_by_ts, val_ts_list, args.n_degree, node_features.shape[1]
    )
    test_Z, test_Y, test_NID, test_TS = make_pack(
        tgn, test_by_ts, test_ts_list, args.n_degree, node_features.shape[1]
    )
    Path(os.path.dirname(args.out) or ".").mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        val_Z=val_Z, val_Y=val_Y, val_NID=val_NID, val_TS=val_TS,
        test_Z=test_Z, test_Y=test_Y, test_NID=test_NID, test_TS=test_TS,
    )
    print(f"[OK] saved -> {args.out} | val: {val_Z.shape} | test: {test_Z.shape}")

    if args.no_eval:
        return

    # ================== Evaluation + Top-K (using npz embedding) ==================
    pack = np.load(args.out)
    val_Z = pack["val_Z"];  val_Y = pack["val_Y"];  val_NID = pack["val_NID"];  val_TS = pack["val_TS"]
    test_Z = pack["test_Z"]; test_Y = pack["test_Y"]; test_NID = pack["test_NID"]; test_TS = pack["test_TS"]

    emb_dim = int(val_Z.shape[1])
    decoder = torch.nn.Linear(emb_dim, 2).to(device)

    if "decoder_state_dict" in ckpt:
        try:
            decoder.load_state_dict(ckpt["decoder_state_dict"], strict=False)
            print(f"[EVAL] decoder restored from {ckpt_path}")
        except Exception as e:
            print(f"[EVAL] decoder size mismatch, train a new head on val... ({e})")
            train_linear_on_val(decoder, val_Z, val_Y, device)
    else:
        print("[EVAL] no decoder in ckpt, train a new head on val...")
        train_linear_on_val(decoder, val_Z, val_Y, device)

    with torch.no_grad():
        val_logits = decoder(torch.from_numpy(val_Z).to(device).float())
        test_logits = decoder(torch.from_numpy(test_Z).to(device).float())

    # Temperature calibration
    get_Tpos = temperature_scaling(val_logits, val_Y, device)
    T_val = float(get_Tpos().item())
    print(f"[EVAL] learned temperature T={T_val:.4f}")

    with torch.no_grad():
        val_probs = torch.softmax(val_logits / get_Tpos(), dim=1)[:, 1].cpu().numpy()
        test_probs = torch.softmax(test_logits / get_Tpos(), dim=1)[:, 1].cpu().numpy()

    # index
    auc = roc_auc_score(test_Y, test_probs) if len(np.unique(test_Y)) > 1 else float("nan")
    pr_auc = average_precision_score(test_Y, test_probs)

    # Select threshold using precision floor
    def select_thr_with_precision_floor(y_true, y_prob, p_floor=0.75):
        prec, rec, thr = precision_recall_curve(y_true, y_prob)
        thr = np.r_[thr, 1.0]
        mask = prec >= p_floor
        if not np.any(mask):
            f1 = 2 * prec * rec / (prec + rec + 1e-12)
            return float(thr[np.nanargmax(f1)])
        idx = np.argmax(rec * mask)
        return float(thr[idx])

    thr = select_thr_with_precision_floor(val_Y, val_probs, p_floor=0.75)
    yhat = (test_probs >= thr).astype(int)
    F1 = f1_score(test_Y, yhat, zero_division=0)

    print(f"[EVAL] TEST AUC={auc:.4f}, PR-AUC={pr_auc:.4f}, F1={F1:.4f} @thr={thr:.2f}")

    # Top-K
    top_list = topk_unique_nodes(
        val_nodes=val_NID, val_ts=val_TS, val_labels=val_Y, val_probs=val_probs,
        test_nodes=test_NID, test_ts=test_TS, test_labels=test_Y, test_probs=test_probs,
        topk=args.topk
    )

    print(f"[TOP-{args.topk}] nid, t, prob, label, split")
    for nid, t, p, y, split in top_list:
        print(f"[{nid}, t={t}, {p:.6f}, label={y}, {split}]")


if __name__ == "__main__":
    main()
