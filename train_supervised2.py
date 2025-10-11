#!/usr/bin/env python
# -*- coding: utf-8 -*-

import math
import logging
import time
import sys
import random
import argparse
import pickle
from pathlib import Path
import os
import torch
import numpy as np
from time import perf_counter

# ===== wall-clock timer =====
_WALL_BEGIN = perf_counter()

# ===== env safety =====
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"
torch.autograd.set_detect_anomaly(True)


USE_TS_IN_DECODER = False   # s is an optional switch that is used as an additional feature to be sent to the decoder input

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

# ---------------------------- parameter ----------------------------
parser = argparse.ArgumentParser('TGN semi-supervised node classification')
parser.add_argument('-d', '--data', type=str, default='wikipedia',
                    help='Dataset name (e.g., wikipedia, reddit, microservice)')
parser.add_argument('--bs', type=int, default=100, help='Batch size')
parser.add_argument('--prefix', type=str, default='', help='Prefix to name checkpoints')
parser.add_argument('--n_degree', type=int, default=10, help='Num neighbors to sample')
parser.add_argument('--n_head', type=int, default=2, help='Attention heads')
parser.add_argument('--n_epoch', type=int, default=1000, help='Training epochs')
parser.add_argument('--n_layer', type=int, default=1, help='Network layers')
parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
parser.add_argument('--patience', type=int, default=5, help='Early stop patience')
parser.add_argument('--n_runs', type=int, default=1, help='Num runs')
parser.add_argument('--drop_out', type=float, default=0.1, help='Dropout')
parser.add_argument('--gpu', type=int, default=0, help='GPU idx (0..); CPU if not available')
parser.add_argument('--node_dim', type=int, default=100, help='Node embedding dim (unused here)')
parser.add_argument('--time_dim', type=int, default=100, help='Time embedding dim (unused here)')
parser.add_argument('--backprop_every', type=int, default=1, help='Backprop freq (unused here)')
parser.add_argument('--use_memory', action='store_true', help='Use TGN memory')
parser.add_argument('--embedding_module', type=str, default="graph_attention",
                    choices=["graph_attention", "graph_sum", "identity", "time"])
parser.add_argument('--message_function', type=str, default="identity", choices=["mlp", "identity"])
parser.add_argument('--aggregator', type=str, default="last", help='Message aggregator type')
parser.add_argument('--memory_update_at_end', action='store_true', help='Update memory at end of batch')
parser.add_argument('--message_dim', type=int, default=100, help='Message dim')
parser.add_argument('--memory_dim', type=int, default=105, help='Memory dim (需与节点特征维度一致)')
parser.add_argument('--different_new_nodes', action='store_true', help='(unused here)')
parser.add_argument('--uniform', action='store_true', help='Uniform neighbor sampling')
parser.add_argument('--randomize_features', action='store_true', help='Randomize node features')
parser.add_argument('--use_destination_embedding_in_message', action='store_true')
parser.add_argument('--use_source_embedding_in_message', action='store_true')
parser.add_argument('--n_neg', type=int, default=1)
parser.add_argument('--use_validation', action='store_true', help='Use validation split')
parser.add_argument('--new_node', action='store_true', help='(unused here)')

# ==== Calibration/threshold related parameters ====
parser.add_argument('--precision_floor', type=float, default=0.75, help='Validation precision floor for Strategy-A threshold selection')

# ==== Only frozen representation evaluation ====
parser.add_argument('--frozen_npz', type=str, default='', help='Eval-only from frozen embeddings in .npz ' '(keys: val_Z, val_Y, test_Z, test_Y).')
parser.add_argument('--ckpt', type=str, default=None, help='Path to checkpoint; overrides {prefix}-{data}-nodecls.pth')

parser.add_argument('--show_topk', action='store_true', help='When using --frozen_npz, print Top-K list over unique nodes')
parser.add_argument('--topk', type=int, default=40, help='Top-K size to print in frozen_npz mode')
args = parser.parse_args()



BATCH_SIZE = args.bs
NUM_NEIGHBORS = args.n_degree
NUM_EPOCH = args.n_epoch
NUM_HEADS = args.n_head
DROP_OUT = args.drop_out
GPU = args.gpu
UNIFORM = args.uniform
DATA = args.data
NUM_LAYER = args.n_layer
LEARNING_RATE = args.lr
USE_MEMORY = args.use_memory
MESSAGE_DIM = args.message_dim
MEMORY_DIM = args.memory_dim

Path("./saved_models/").mkdir(parents=True, exist_ok=True)
Path("./saved_checkpoints/").mkdir(parents=True, exist_ok=True)
os.makedirs("log", exist_ok=True)
MODEL_BEST_PATH = f'./saved_models/{args.prefix}-{DATA}-nodecls.pth'

# ---------------------------- logger ----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)
fh = logging.FileHandler('log/{}.log'.format(str(time.time())))
fh.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.WARN)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter); ch.setFormatter(formatter)
logger.addHandler(fh); logger.addHandler(ch)
logger.info(args)

# ======================================================================
# ============== Just use frozen_npz to evaluate and exit directly ====================
# ======================================================================
if args.frozen_npz:
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    from sklearn.metrics import precision_score, recall_score, precision_recall_curve

    device_string = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_string)

    def _eval_with_frozen_npz(npz_path, default_ckpt_path,
                              precision_floor=0.75, device=torch.device('cpu'),
                              show_topk=False, topk=40, user_ckpt=None):
        print(f"[FROZEN] Loading {npz_path}")
        npz = np.load(npz_path)

        # Required keys
        for k in ['val_Z', 'val_Y', 'test_Z', 'test_Y']:
            if k not in npz.files:
                raise ValueError(f"npz missing key: {k}")

        # Optional key (only used for Top-K display, not involved in model input)
        has_nid = all(k in npz.files for k in ['val_NID','test_NID'])
        has_ts  = all(k in npz.files for k in ['val_TS','test_TS'])

        val_Z  = torch.from_numpy(npz['val_Z']).float().to(device)   # [Nv, D]
        val_Y  = torch.from_numpy(npz['val_Y']).long().to(device)    # [Nv]
        test_Z = torch.from_numpy(npz['test_Z']).float().to(device)  # [Nt, D]
        test_Y = torch.from_numpy(npz['test_Y']).long().to(device)   # [Nt]
        in_dim = int(val_Z.shape[1])

        # ---- Read ckpt and strictly match dimensions----
        ckpt_path = user_ckpt if (user_ckpt is not None) else default_ckpt_path
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device)
        dec_sd = ckpt.get('decoder_state_dict', None)
        if dec_sd is None:
            raise RuntimeError(f'There is no decoder_state_dict in the checkpoint: {ckpt_path}')

        in_dim_ckpt = int(dec_sd['weight'].shape[1])   # Linear: [2, in_dim]
        if in_dim_ckpt != in_dim:
            raise RuntimeError(
                f"Decoder input dimension mismatch: ckpt={in_dim_ckpt}, npz(val_Z)={in_dim}. "
            )

        decoder = torch.nn.Linear(in_dim_ckpt, 2).to(device)
        decoder.load_state_dict(dec_sd, strict=True)
        decoder.eval()
        print(f"[FROZEN] decoder restored from {ckpt_path} | in_dim={in_dim_ckpt}")

        # ---- Temperature calibration: previously obtained logits of val (no_grad, to avoid secondary reverse)----
        with torch.no_grad():
            val_logits = decoder(val_Z)  # [Nv, 2]

        s = torch.nn.Parameter(torch.zeros(1, device=device))
        optT = torch.optim.Adam([s], lr=0.05)
        def get_Tpos(): return torch.nn.functional.softplus(s) + 1e-3
        for _ in range(200):
            optT.zero_grad()
            z = val_logits / get_Tpos()
            loss = torch.nn.functional.cross_entropy(z, val_Y)
            loss.backward()
            optT.step()
        print(f"[FROZEN] learned T={float(get_Tpos()):.4f}")

        # ---- Select the threshold with the lower limit of Precision on the validation set----
        with torch.no_grad():
            val_prob = torch.softmax(val_logits / get_Tpos(), dim=1)[:, 1].cpu().numpy()
        val_true = val_Y.cpu().numpy()
        prec, rec, thr = precision_recall_curve(val_true, val_prob)
        thr = np.r_[thr, 1.0]
        mask = prec >= precision_floor
        if not np.any(mask):
            f1 = 2 * prec * rec / (prec + rec + 1e-12)
            thr_A = float(thr[np.nanargmax(f1)])
        else:
            thr_A = float(thr[np.argmax(rec * mask)])
        print(f"[FROZEN] precision floor={precision_floor:.2f} -> thr={thr_A:.2f}")

        # ---- Test set: calibration + thresholding ----
        with torch.no_grad():
            test_logits = decoder(test_Z)
            test_prob = torch.softmax(test_logits / get_Tpos(), dim=1)[:, 1].cpu().numpy()
        y = test_Y.cpu().numpy()
        auc   = roc_auc_score(y, test_prob) if len(np.unique(y)) > 1 else float('nan')
        prauc = average_precision_score(y, test_prob)
        yhat  = (test_prob >= thr_A).astype(int)
        f1    = f1_score(y, yhat, zero_division=0)
        p     = precision_score(y, yhat, zero_division=0)
        r     = recall_score(y, yhat, zero_division=0)
        print(f"[FROZEN-TEST] AUC={auc:.4f}, PR-AUC={prauc:.4f}, "
              f"Precision={p:.4f}, Recall={r:.4f}, F1={f1:.4f} @thr={thr_A:.2f}")

        # ---- Optional: Print the Top-K (maximum probability of unique node) ----
        if show_topk and has_nid:
            with torch.no_grad():
                val_probs_cal  = val_prob
                test_probs_cal = torch.softmax(test_logits / get_Tpos(), dim=1)[:, 1].cpu().numpy()

            val_nodes  = npz['val_NID'];  test_nodes = npz['test_NID']

            val_ts = npz['val_TS'] if has_ts else np.zeros_like(val_nodes)
            test_ts = npz['test_TS'] if has_ts else np.zeros_like(test_nodes)
            val_lab = npz['val_Y'];       test_lab  = npz['test_Y']

            def _topk_unique_nodes(val_nodes, val_ts, val_labels, val_probs,
                                   test_nodes, test_ts, test_labels, test_probs, topk=40):
                nid_all  = np.concatenate([val_nodes,  test_nodes]).astype(np.int64)
                ts_all   = np.concatenate([val_ts,     test_ts]).astype(np.int64)
                lab_all  = np.concatenate([val_labels, test_labels]).astype(np.int64)
                prob_all = np.concatenate([val_probs,  test_probs]).astype(np.float32)
                split_all = np.array(['val'] * len(val_nodes) + ['test'] * len(test_nodes))

                best = {}  # nid -> (ts, prob, label, split)
                for nid, t, p, y, sp in zip(nid_all, ts_all, prob_all, lab_all, split_all):
                    if (nid not in best) or (p > best[nid][1]):
                        best[nid] = (int(t), float(p), int(y), sp)

                ranked = sorted([(nid,)+best[nid] for nid in best], key=lambda x: x[2], reverse=True)
                return ranked[:topk]

            top_list = _topk_unique_nodes(
                val_nodes, val_ts, val_lab, val_probs_cal,
                test_nodes, test_ts, test_lab, test_probs_cal,
                topk=topk
            )
            print(f"[TOP-{topk}] nid, t, prob, label, split")
            for nid, t, p, y, sp in top_list:
                print(f"[{nid}, t={t}, {p:.6f}, label={y}, {sp}]")
        elif show_topk:
            print("[FROZEN] No val_NID/test_NID in npz, cannot print Top-K.")

    _eval_with_frozen_npz(
        args.frozen_npz,
        MODEL_BEST_PATH,
        precision_floor=args.precision_floor,
        device=device,
        show_topk=args.show_topk,
        topk=args.topk,
        user_ckpt=args.ckpt
    )
    print(f"[TIME] total wall-clock: {perf_counter() - _WALL_BEGIN:.3f}s")
    sys.exit(0)

# ======================================================================
# ===================== Normal training/evaluation main process=====================
# ======================================================================

from model.tgn import TGN
from utils.utils import EarlyStopMonitor, get_neighbor_finder
from utils.data_processing import compute_time_statistics, get_data_node_classification
from utils.prepreprocess_data_labels import load_label_splits
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.metrics import precision_score, recall_score
from sklearn.metrics import precision_recall_curve

# ---------------------------- Data loading (event stream + features) ----------------------------
full_data, node_features, edge_features, train_data, val_data, test_data = \
  get_data_node_classification(DATA, use_validation=args.use_validation)

NUM_NODES = int(node_features.shape[0])
logger.info(f"NUM_NODES(from node_features) = {NUM_NODES}")

def cat_ids_from_split(split_by_ts, ts_list):
    ids = []
    for t in ts_list:
        try:
            key = int(t)
        except Exception:
            key = int(t.item())
        nodes_t, _ = split_by_ts[key]
        if nodes_t is not None and nodes_t.numel() > 0:
            ids.append(nodes_t.detach().long().cpu())
    if len(ids) == 0:
        return torch.empty(0, dtype=torch.long)
    return torch.cat(ids, dim=0)

max_idx = NUM_NODES - 1
train_ngh_finder = get_neighbor_finder(train_data, uniform=UNIFORM, max_node_idx=max_idx)


device_string = 'cuda:{}'.format(GPU) if torch.cuda.is_available() else 'cpu'
device = torch.device(device_string)
print("Device in use:", device)

# Time statistics
mean_time_shift_src, std_time_shift_src, mean_time_shift_dst, std_time_shift_dst = \
  compute_time_statistics(train_data.sources, train_data.destinations, train_data.timestamps)

# memory_dim automatically aligns node feature dimensions
feat_dim = int(node_features.shape[1])
if MEMORY_DIM != feat_dim:
    logger.warning(f"memory_dim({MEMORY_DIM}) != node_feat_dim({feat_dim})，自动对齐为 {feat_dim}")
    MEMORY_DIM = feat_dim

# ---------------------------- Initialize TGN ----------------------------
tgn = TGN(neighbor_finder=train_ngh_finder, node_features=node_features,
          edge_features=edge_features, device=device,
          n_layers=NUM_LAYER, n_heads=NUM_HEADS, dropout=DROP_OUT, use_memory=USE_MEMORY,
          message_dimension=MESSAGE_DIM, memory_dimension=MEMORY_DIM,
          memory_update_at_start=not args.memory_update_at_end,
          embedding_module_type=args.embedding_module, message_function=args.message_function,
          aggregator_type=args.aggregator, n_neighbors=NUM_NEIGHBORS,
          mean_time_shift_src=mean_time_shift_src, std_time_shift_src=std_time_shift_src,
          mean_time_shift_dst=mean_time_shift_dst, std_time_shift_dst=std_time_shift_dst,
          use_destination_embedding_in_message=args.use_destination_embedding_in_message,
          use_source_embedding_in_message=args.use_source_embedding_in_message).to(device)

# Get the representation of a node at a given ts
def get_node_embeddings_at_ts(tgn_model, node_ids_np, ts_int, n_neighbors):
    node_ids_np = np.array(node_ids_np, dtype=np.int32)
    ts_np = np.full_like(node_ids_np, fill_value=ts_int)
    with torch.no_grad():
        src_emb, _, _ = tgn_model.compute_temporal_embeddings(
            node_ids_np, node_ids_np, node_ids_np, ts_np, np.zeros_like(node_ids_np), n_neighbors
        )
    return src_emb  # [B, emb_dim]

# ---------------------------- Loading semi-supervised labels ----------------------------
data_dir = os.path.join("data", DATA)
(train_by_ts, val_by_ts, test_by_ts,
 train_ts_list, val_ts_list, test_ts_list) = load_label_splits(
    data_dir=data_dir, as_torch=True, device=device
)
print("train ts:", train_ts_list, "val ts:", val_ts_list, "test ts:", test_ts_list)

# ---------------------------- Detect embedding dimensions & define decoder ----------------------------
logger.info('Start training node classification task')

# Use a moment of the training set to detect the embedding dimension
probe_ts = train_ts_list[0]
probe_nodes, _ = train_by_ts[probe_ts]
probe_z = get_node_embeddings_at_ts(tgn, probe_nodes.detach().cpu().numpy(), probe_ts, NUM_NEIGHBORS)
emb_dim = probe_z.shape[1]

in_dim = emb_dim + (1 if USE_TS_IN_DECODER else 0)
decoder = torch.nn.Linear(in_dim, 2).to(device)

# Class imbalance weighting
pos = 0; tot = 0
for t_lab in train_ts_list:
    _, labs = train_by_ts[t_lab]
    pos += int(labs.sum().item())
    tot += int(labs.numel())
neg = max(tot - pos, 1)
w_neg, w_pos = 1.0, (neg / pos if pos > 0 else 1.0)
class_weights = torch.tensor([w_neg, w_pos], dtype=torch.float32, device=device)

decoder_optimizer = torch.optim.Adam(decoder.parameters(), lr=LEARNING_RATE)
clf_criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

# Optional: Restore the existing best ckpt
best_thr_for_test = 0.5
if os.path.exists(MODEL_BEST_PATH):
    ckpt = torch.load(MODEL_BEST_PATH, map_location=device)
    if 'tgn_state_dict' in ckpt:
        tgn.load_state_dict(ckpt['tgn_state_dict'], strict=False)
    if 'decoder_state_dict' in ckpt:
        decoder.load_state_dict(ckpt['decoder_state_dict'], strict=False)
    best_thr_for_test = ckpt.get('best_thr', 0.5)
    print(f'Loaded best checkpoint: {MODEL_BEST_PATH} (best_thr={best_thr_for_test:.2f})')
else:
    print(f'No best checkpoint yet: {MODEL_BEST_PATH}')

# ---------------------------- Assessment Assistance----------------------------
@torch.no_grad()
def eval_split(split_by_ts, ts_list, use_best_thr=False, given_thr=0.5):
    tgn.eval(); decoder.eval()
    if USE_MEMORY:
        tgn.memory.__init_memory__()
    all_prob, all_label = [], []
    for t_lab in ts_list:
        nodes_t, labels_t = split_by_ts[t_lab]
        if nodes_t.numel() == 0:
            continue
        z = get_node_embeddings_at_ts(tgn, nodes_t.detach().cpu().numpy(), t_lab, NUM_NEIGHBORS)
        if USE_TS_IN_DECODER:
            T_max = max(train_ts_list + val_ts_list + test_ts_list)
            x = float(t_lab) / float(T_max)
            ts_col = torch.full((z.size(0), 1), x, device=device, dtype=torch.float32)
            z = torch.cat([z, ts_col], dim=1)
        prob = torch.softmax(decoder(z), dim=1)[:, 1].cpu().numpy()
        all_prob.append(prob)
        all_label.append(labels_t.cpu().numpy())
    if len(all_prob) == 0:
        return 0.0, 0.0, 0.5
    y_prob = np.concatenate(all_prob); y_true = np.concatenate(all_label)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.0
    if use_best_thr:
        thrs = np.linspace(0.0, 1.0, 101)
        f1s = []
        for t in thrs:
            y_pred = (y_prob >= t).astype(int)
            f1s.append(f1_score(y_true, y_pred, zero_division=0))
        best_idx = int(np.argmax(f1s))
        return auc, float(f1s[best_idx]), float(thrs[best_idx])
    else:
        y_pred = (y_prob >= given_thr).astype(int)
        return auc, f1_score(y_true, y_pred, zero_division=0), given_thr

@torch.no_grad()
def collect_logits_labels(split_by_ts, ts_list):
    tgn.eval(); decoder.eval()
    if USE_MEMORY:
        tgn.memory.__init_memory__()
    all_logits, all_labels = [], []
    for t_lab in sorted(ts_list):
        nodes_t, labels_t = split_by_ts[t_lab]
        if nodes_t.numel() == 0:
            continue
        z = get_node_embeddings_at_ts(tgn, nodes_t.detach().cpu().numpy(), t_lab, NUM_NEIGHBORS)
        if USE_TS_IN_DECODER:
            T_max = max(train_ts_list + val_ts_list + test_ts_list)
            x = float(t_lab) / float(T_max)
            ts_col = torch.full((z.size(0), 1), x, device=device, dtype=torch.float32)
            z = torch.cat([z, ts_col], dim=1)
        logits = decoder(z)
        all_logits.append(logits)
        all_labels.append(labels_t)
    if len(all_logits) == 0:
        return torch.empty(0, 2, device=device), torch.empty(0, dtype=torch.long, device=device)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0).long()

# ---------------------------- Training loop----------------------------
val_aucs, train_losses = [], []
from utils.utils import EarlyStopMonitor
early_stopper = EarlyStopMonitor(max_round=args.patience)

best_val_auc = -1.0

for epoch in range(NUM_EPOCH):
    if USE_MEMORY:
        tgn.memory.__init_memory__()
    start_epoch = time.time()
    tgn.train(); decoder.train()

    epoch_loss, num_ex = 0.0, 0
    for t_lab in train_ts_list:
        nodes_t, labels_t = train_by_ts[t_lab]
        if nodes_t.numel() == 0:
            continue
        z = get_node_embeddings_at_ts(tgn, nodes_t.detach().cpu().numpy(), t_lab, NUM_NEIGHBORS)
        if USE_TS_IN_DECODER:
            T_max = max(train_ts_list + val_ts_list + test_ts_list)
            x = float(t_lab) / float(T_max)
            ts_col = torch.full((z.size(0), 1), x, device=device, dtype=torch.float32)
            z = torch.cat([z, ts_col], dim=1)
        logits = decoder(z)
        loss = clf_criterion(logits, labels_t)

        decoder_optimizer.zero_grad()
        if 'tgn_optimizer' not in globals():
            tgn_optimizer = torch.optim.Adam(tgn.parameters(), lr=LEARNING_RATE * 0.5)
        tgn_optimizer.zero_grad()

        loss.backward()
        decoder_optimizer.step()
        tgn_optimizer.step()

        epoch_loss += float(loss.detach().cpu()) * int(nodes_t.numel())
        num_ex += int(nodes_t.numel())

    avg_loss = epoch_loss / max(num_ex, 1)
    train_losses.append(avg_loss)

    val_auc, val_f1, best_thr = eval_split(val_by_ts, val_ts_list, use_best_thr=True)
    val_aucs.append(val_auc)
    logger.info(
        f'Epoch {epoch}: train loss: {avg_loss:.6f}, '
        f'val AUC: {val_auc:.4f}, best F1: {val_f1:.4f} '
        f'@thr={best_thr:.2f}, time: {time.time() - start_epoch:.2f}s'
    )
    improved = val_auc > best_val_auc
    if improved:
        best_val_auc = val_auc
        best_thr_for_test = best_thr
        os.makedirs('saved_models', exist_ok=True)
        torch.save({
            'tgn_state_dict': tgn.state_dict(),
            'decoder_state_dict': decoder.state_dict(),
            'epoch': epoch,
            'val_auc': val_auc,
            'val_f1': val_f1,
            'best_thr': best_thr_for_test,
        }, MODEL_BEST_PATH)

    if args.use_validation and early_stopper.early_stop_check(val_auc):
        logger.info('No improvement, stop.')
        break

# ---------------------------- Test (load best ckpt + best threshold) ----------------------------
if os.path.exists(MODEL_BEST_PATH):
    ckpt = torch.load(MODEL_BEST_PATH, map_location=device)
    if 'decoder_state_dict' in ckpt:
        decoder.load_state_dict(ckpt['decoder_state_dict'], strict=False)
    if 'tgn_state_dict' in ckpt:
        tgn.load_state_dict(ckpt['tgn_state_dict'], strict=False)
    best_thr_for_test = ckpt.get('best_thr', best_thr_for_test)

# ====== Calibration (validation set) ======
val_logits, val_labels = collect_logits_labels(val_by_ts, val_ts_list)
s = torch.nn.Parameter(torch.zeros(1, device=device))
opt = torch.optim.Adam([s], lr=0.05)
def get_Tpos(): return torch.nn.functional.softplus(s) + 1e-3
for _ in range(200):
    opt.zero_grad()
    z = val_logits / get_Tpos()
    loss = torch.nn.functional.cross_entropy(z, val_labels)
    loss.backward()
    opt.step()
Tpos_val = float(get_Tpos().item())
print(f"[CAL] learned positive temperature T = {Tpos_val:.4f}")

with torch.no_grad():
    val_probs_cal = torch.softmax(val_logits / get_Tpos(), dim=1)[:, 1].cpu().numpy()
    val_y = val_labels.cpu().numpy()
    thrs = np.linspace(0.0, 1.0, 101)
    from sklearn.metrics import f1_score
    f1s = [(t, f1_score(val_y, (val_probs_cal >= t).astype(int), zero_division=0)) for t in thrs]
    best_thr_cal, best_f1_val_cal = max(f1s, key=lambda x: x[1])
    print(f"[CAL] val best F1={best_f1_val_cal:.4f} @thr={best_thr_cal:.2f}")

from sklearn.metrics import precision_recall_curve
def select_thr_with_precision_floor(y_true, y_prob, p_floor=0.75):
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    thr = np.r_[thr, 1.0]
    mask = prec >= p_floor
    if not np.any(mask):
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        return float(thr[np.nanargmax(f1)])
    idx = np.argmax(rec * mask)
    return float(thr[idx])

thr_A_cal = select_thr_with_precision_floor(val_y, val_probs_cal, p_floor=args.precision_floor)
print(f"[CAL-A] chosen by Precision floor={args.precision_floor:.2f}: thr={thr_A_cal:.2f}")


test_auc, test_f1, _ = eval_split(test_by_ts, test_ts_list, use_best_thr=False, given_thr=best_thr_for_test)
logger.info(f'[TEST] AUC={test_auc:.4f} F1={test_f1:.4f} @thr={best_thr_for_test:.2f}')

# ====== Test set (after calibration) ======
@torch.no_grad()
def collect_probs_y(split_by_ts, ts_list):
    tgn.eval(); decoder.eval()
    if USE_MEMORY:
        tgn.memory.__init_memory__()
    probs, labels, ts_marks = [], [], []
    for t_lab in sorted(ts_list):
        nodes_t, labels_t = split_by_ts[t_lab]
        if nodes_t.numel() == 0: continue
        z = get_node_embeddings_at_ts(tgn, nodes_t.detach().cpu().numpy(), t_lab, NUM_NEIGHBORS)
        if USE_TS_IN_DECODER:
            T_max = max(train_ts_list + val_ts_list + test_ts_list)
            x = float(t_lab) / float(T_max)
            ts_col = torch.full((z.size(0), 1), x, device=device, dtype=torch.float32)
            z = torch.cat([z, ts_col], dim=1)
        pr = torch.softmax(decoder(z) / get_Tpos(), dim=1)[:, 1].cpu().numpy()
        probs.append(pr)
        labels.append(labels_t.cpu().numpy())
        ts_marks.extend([t_lab]*len(pr))
    return np.concatenate(probs), np.concatenate(labels), np.array(ts_marks)

test_probs_cal, y_true, ts_marks = collect_probs_y(test_by_ts, test_ts_list)

from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score
yhat_A = (test_probs_cal >= thr_A_cal).astype(int)
auc_cal = roc_auc_score(y_true, test_probs_cal) if len(np.unique(y_true)) > 1 else float('nan')
pr_cal  = average_precision_score(y_true, test_probs_cal)
f1_A    = f1_score(y_true, yhat_A, zero_division=0)
p_A     = precision_score(y_true, yhat_A, zero_division=0)
r_A     = recall_score(y_true, yhat_A, zero_division=0)
print(f"[TEST-CAL@A] AUC={auc_cal:.4f}, PR-AUC={pr_cal:.4f}, "
      f"Precision={p_A:.4f}, Recall={r_A:.4f}, F1={f1_A:.4f} "
      f"@thr={thr_A_cal:.2f} (T={float(get_Tpos()):.4f}, P_floor={args.precision_floor:.2f})")


@torch.no_grad()
def collect_probs_y_uncal(split_by_ts, ts_list):
    tgn.eval(); decoder.eval()
    if USE_MEMORY:
        tgn.memory.__init_memory__()
    probs, labels, ts_marks = [], [], []
    for t_lab in sorted(ts_list):
        nodes_t, labels_t = split_by_ts[t_lab]
        if nodes_t.numel() == 0: continue
        z = get_node_embeddings_at_ts(tgn, nodes_t.detach().cpu().numpy(), t_lab, NUM_NEIGHBORS)
        if USE_TS_IN_DECODER:
            T_max = max(train_ts_list + val_ts_list + test_ts_list)
            x = float(t_lab) / float(T_max)
            ts_col = torch.full((z.size(0), 1), x, device=device, dtype=torch.float32)
            z = torch.cat([z, ts_col], dim=1)
        pr = torch.softmax(decoder(z), dim=1)[:, 1].cpu().numpy()
        probs.append(pr)
        labels.append(labels_t.cpu().numpy())
        ts_marks.extend([t_lab]*len(pr))
    return np.concatenate(probs), np.concatenate(labels), np.array(ts_marks)

probs_uncal, y_true_uncal, ts_marks_uncal = collect_probs_y_uncal(test_by_ts, test_ts_list)
test_auc_all = roc_auc_score(y_true_uncal, probs_uncal) if len(np.unique(y_true_uncal)) > 1 else float('nan')
test_prauc_all = average_precision_score(y_true_uncal, probs_uncal)
y_pred_uncal = (probs_uncal >= best_thr_for_test).astype(int)
test_f1_all = f1_score(y_true_uncal, y_pred_uncal, zero_division=0)
test_prec_all = precision_score(y_true_uncal, y_pred_uncal, zero_division=0)
test_rec_all  = recall_score(y_true_uncal, y_pred_uncal, zero_division=0)
print(f"[TEST-ALL] AUC={test_auc_all:.4f}, PR-AUC={test_prauc_all:.4f}, "
      f"Precision={test_prec_all:.4f}, Recall={test_rec_all:.4f}, "
      f"F1={test_f1_all:.4f} @thr={best_thr_for_test:.2f}")

for t in sorted(np.unique(ts_marks_uncal)):
    sel = ts_marks_uncal == t
    if sel.sum() == 0 or len(np.unique(y_true_uncal[sel])) < 2:
        print(f"[TEST@t={t}] too few positives/negatives, skip AUC")
        continue
    auc_t = roc_auc_score(y_true_uncal[sel], probs_uncal[sel])
    pr_t  = average_precision_score(y_true_uncal[sel], probs_uncal[sel])
    yhat_t = (probs_uncal[sel] >= best_thr_for_test).astype(int)
    f1_t  = f1_score(y_true_uncal[sel], yhat_t, zero_division=0)
    p_t   = precision_score(y_true_uncal[sel], yhat_t, zero_division=0)
    r_t   = recall_score(y_true_uncal[sel], yhat_t, zero_division=0)
    print(f"[TEST@t={t}] AUC={auc_t:.4f}, PR-AUC={pr_t:.4f}, "
          f"Precision={p_t:.4f}, Recall={r_t:.4f}, F1={f1_t:.4f}")

def bootstrap_ci(metric_fn, y, p, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    stats = []
    n_s = len(y)
    for _ in range(n):
        idx = rng.randint(0, n_s, n_s)
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(metric_fn(y[idx], p[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5]) if stats else (float('nan'), float('nan'))
    return lo, hi

auc_lo, auc_hi = bootstrap_ci(lambda yt, pt: roc_auc_score(yt, pt), y_true_uncal, probs_uncal)
pra_lo, pra_hi = bootstrap_ci(lambda yt, pt: average_precision_score(yt, pt), y_true_uncal, probs_uncal)
print(f"[TEST-ALL] AUC 95% CI: [{auc_lo:.4f}, {auc_hi:.4f}] | PR-AUC 95% CI: [{pra_lo:.4f}, {pra_hi:.4f}]")

def ece_brier(p, y, n_bins=10):
    bins = np.linspace(0, 1, n_bins+1)
    ece = 0.0
    brier = np.mean((p - y)**2)
    N = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        sel = (p >= lo) & (p < hi if i < n_bins-1 else p <= hi)
        if sel.sum() == 0: continue
        conf = p[sel].mean()
        acc  = y[sel].mean()
        ece += (sel.sum()/N) * abs(acc - conf)
    return ece, brier
ece, brier = ece_brier(probs_uncal, y_true_uncal, n_bins=10)
print(f"[TEST-ALL] ECE={ece:.4f}, Brier={brier:.6f}")

@torch.no_grad()
def top_unique_by_maxprob_both(val_by_ts, val_ts_list, test_by_ts, test_ts_list, topk=40, use_calibrated=False):
    tgn.eval(); decoder.eval()
    if USE_MEMORY:
        tgn.memory.__init_memory__()

    timeline = []
    for t in val_ts_list:  timeline.append((int(t), 'val'))
    for t in test_ts_list: timeline.append((int(t), 'test'))
    timeline.sort(key=lambda x: x[0])

    best = {}  # nid -> (t, prob, label, tag)
    for t_lab, tag in timeline:
        if tag == 'val':
            nodes_t, labels_t = val_by_ts[t_lab]
        else:
            nodes_t, labels_t = test_by_ts[t_lab]
        if nodes_t.numel() == 0:
            continue
        z = get_node_embeddings_at_ts(tgn, nodes_t.detach().cpu().numpy(), t_lab, NUM_NEIGHBORS)
        if USE_TS_IN_DECODER:
            T_max = max(train_ts_list + val_ts_list + test_ts_list)
            x = float(t_lab) / float(T_max)
            ts_col = torch.full((z.size(0), 1), x, device=device, dtype=torch.float32)
            z = torch.cat([z, ts_col], dim=1)
        logits = decoder(z)
        if use_calibrated:
            logits = logits / get_Tpos()
        prob1 = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        nids = nodes_t.detach().cpu().numpy()
        labs = labels_t.detach().cpu().numpy()
        for nid, p, y in zip(nids, prob1, labs):
            nid = int(nid); p = float(p); y = int(y)
            if (nid not in best) or (p > best[nid][1]):
                best[nid] = (t_lab, p, y, tag)

    ranked = sorted([(nid,)+best[nid] for nid in best], key=lambda x: x[2], reverse=True)
    return ranked[:topk]

topK = top_unique_by_maxprob_both(val_by_ts, val_ts_list, test_by_ts, test_ts_list,
                                  topk=40, use_calibrated=True)
for nid, t, p, y, split_tag in topK:
    print(f"[{nid}, t={t}, {p:.6f}, 'label={y}', '{split_tag}']")

print(f"[TIME] total wall-clock: {perf_counter() - _WALL_BEGIN:.3f}s")
