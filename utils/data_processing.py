import numpy as np
import random
import pandas as pd


class Data:
  def __init__(self, sources, destinations, timestamps, edge_idxs, labels):
    self.sources = sources
    self.destinations = destinations
    self.timestamps = timestamps
    self.edge_idxs = edge_idxs
    self.labels = labels
    self.n_interactions = len(sources)
    self.unique_nodes = set(sources) | set(destinations)
    self.n_unique_nodes = len(self.unique_nodes)


def get_data_node_classification(dataset_name, use_validation=False):
  """
  Compatible with your data directory structure:
  data/{dataset}/ml_{dataset}.csv (no headers: u, i, ts, label, idx)
  data/{dataset}/ml_{dataset}_node.npy
  data/{dataset}/ml_{dataset}_edge.npy
  If .npy is missing, use all zeros to fill in the placeholders.
  If ts are all the same, use 70/15/15 to split the data sequentially to avoid empty val/test fields.
  """
  import os

  data_dir = os.path.join('data', dataset_name)
  csv_path = os.path.join(data_dir, f'ml_{dataset_name}.csv')
  node_npy = os.path.join(data_dir, f'ml_{dataset_name}_node.npy')
  edge_npy = os.path.join(data_dir, f'ml_{dataset_name}_edge.npy')

  if not os.path.exists(csv_path):
    # 兼容旧路径（原仓库写法）
    legacy_csv = f'./data/ml_{dataset_name}.csv'
    if not os.path.exists(legacy_csv):
      raise FileNotFoundError(
        f"Event stream file not found: {csv_path} or {legacy_csv}\n"
      )
    csv_path = legacy_csv
    node_npy = f'./data/ml_{dataset_name}_node.npy'
    edge_npy = f'./data/ml_{dataset_name}_edge.npy'


  graph_df = pd.read_csv(csv_path, header=None, names=['u', 'i', 'ts', 'label', 'idx'])

  # Node/edge features
  if os.path.exists(node_npy):
    node_features = np.load(node_npy)
  else:
    num_nodes = int(max(graph_df['u'].max(), graph_df['i'].max())) + 1
    node_features = np.zeros((num_nodes, 1), dtype=np.float32)

  if os.path.exists(edge_npy):
    edge_features = np.load(edge_npy)
  else:
    num_edges = int(graph_df.shape[0])
    edge_features = np.zeros((num_edges, 1), dtype=np.float32)

  #
  sources = graph_df.u.values
  destinations = graph_df.i.values
  edge_idxs = graph_df.idx.values
  labels = graph_df.label.values
  timestamps = graph_df.ts.values

  # ===Split by time===
  if timestamps.min() == timestamps.max():
    n = len(graph_df)
    order = np.arange(n)
    if use_validation:
      train_end = int(0.70 * n)
      test_start = int(0.85 * n)
      train_mask = (order < train_end)
      val_mask = (order >= train_end) & (order < test_start)
      test_mask = (order >= test_start)
    else:
      train_end = int(0.85 * n)
      train_mask = (order < train_end)
      val_mask = (order >= train_end)
      test_mask = (order >= train_end)
  else:
    val_time, test_time = list(np.quantile(timestamps, [0.70, 0.85]))
    train_mask = timestamps <= (val_time if use_validation else test_time)
    test_mask  = timestamps > test_time
    val_mask   = np.logical_and(timestamps <= test_time, timestamps > val_time) if use_validation else test_mask

  full_data = Data(sources, destinations, timestamps, edge_idxs, labels)
  train_data = Data(sources[train_mask], destinations[train_mask], timestamps[train_mask],
                    edge_idxs[train_mask], labels[train_mask])
  val_data   = Data(sources[val_mask], destinations[val_mask], timestamps[val_mask],
                    edge_idxs[val_mask], labels[val_mask])
  test_data  = Data(sources[test_mask], destinations[test_mask], timestamps[test_mask],
                    edge_idxs[test_mask], labels[test_mask])

  return full_data, node_features, edge_features, train_data, val_data, test_data

def get_data(dataset_name, different_new_nodes_between_val_and_test=False, randomize_features=False):


  import os

  data_dir = os.path.join('data', dataset_name)
  csv_path = os.path.join(data_dir, f'ml_{dataset_name}.csv')
  node_npy = os.path.join(data_dir, f'ml_{dataset_name}_node.npy')
  edge_npy = os.path.join(data_dir, f'ml_{dataset_name}_edge.npy')

  if not os.path.exists(csv_path):
    legacy_csv = f'./data/ml_{dataset_name}.csv'
    if not os.path.exists(legacy_csv):
      raise FileNotFoundError(
        f"Event stream file not found: {csv_path} or {legacy_csv}"
      )
    csv_path = legacy_csv
    node_npy = f'./data/ml_{dataset_name}_node.npy'
    edge_npy = f'./data/ml_{dataset_name}_edge.npy'

  graph_df = pd.read_csv(csv_path, header=None, names=['u', 'i', 'ts', 'label', 'idx'])

  if os.path.exists(edge_npy):
    edge_features = np.load(edge_npy)
  else:
    edge_features = np.zeros((graph_df.shape[0], 1), dtype=np.float32)

  if os.path.exists(node_npy):
    node_features = np.load(node_npy)
  else:
    num_nodes = int(max(graph_df['u'].max(), graph_df['i'].max())) + 1
    node_features = np.zeros((num_nodes, 1), dtype=np.float32)

  if randomize_features:
    node_features = np.random.rand(node_features.shape[0], node_features.shape[1]).astype(np.float32)

  sources = graph_df.u.values
  destinations = graph_df.i.values
  edge_idxs = graph_df.idx.values
  labels = graph_df.label.values
  timestamps = graph_df.ts.values

  full_data = Data(sources, destinations, timestamps, edge_idxs, labels)

  random.seed(2020)
  node_set = set(sources) | set(destinations)
  n_total_unique_nodes = len(node_set)

  # Time/sequence segmentation
  if timestamps.min() == timestamps.max():
    n = len(graph_df)
    order = np.arange(n)
    train_end = int(0.70 * n)
    test_start = int(0.85 * n)
    base_train_mask = (order < train_end)
    val_mask = (order >= train_end) & (order < test_start)
    test_mask = (order >= test_start)
  else:
    val_time, test_time = list(np.quantile(timestamps, [0.70, 0.85]))
    base_train_mask = (timestamps <= val_time)
    val_mask = np.logical_and(timestamps <= test_time, timestamps > val_time)
    test_mask = (timestamps > test_time)

  #
  test_node_set = set(sources[val_mask | test_mask]).union(set(destinations[val_mask | test_mask]))
  new_test_node_set = set(random.sample(test_node_set, max(1, int(0.1 * n_total_unique_nodes))))

  new_test_source_mask = graph_df.u.map(lambda x: x in new_test_node_set).values
  new_test_destination_mask = graph_df.i.map(lambda x: x in new_test_node_set).values
  observed_edges_mask = np.logical_and(~new_test_source_mask, ~new_test_destination_mask)

  train_mask = np.logical_and(base_train_mask, observed_edges_mask)

  train_data = Data(sources[train_mask], destinations[train_mask], timestamps[train_mask],
                    edge_idxs[train_mask], labels[train_mask])

  train_node_set = set(train_data.sources).union(train_data.destinations)
  new_node_set = node_set - train_node_set

  if different_new_nodes_between_val_and_test:
    n_new_nodes = max(1, len(new_test_node_set) // 2)
    val_new_node_set = set(list(new_test_node_set)[:n_new_nodes])
    test_new_node_set = set(list(new_test_node_set)[n_new_nodes:])
    edge_contains_new_val_node_mask = np.array(
      [(a in val_new_node_set or b in val_new_node_set) for a, b in zip(sources, destinations)])
    edge_contains_new_test_node_mask = np.array(
      [(a in test_new_node_set or b in test_new_node_set) for a, b in zip(sources, destinations)])
    new_node_val_mask = np.logical_and(val_mask, edge_contains_new_val_node_mask)
    new_node_test_mask = np.logical_and(test_mask, edge_contains_new_test_node_mask)
  else:
    edge_contains_new_node_mask = np.array(
      [(a in new_node_set or b in new_node_set) for a, b in zip(sources, destinations)])
    new_node_val_mask = np.logical_and(val_mask, edge_contains_new_node_mask)
    new_node_test_mask = np.logical_and(test_mask, edge_contains_new_node_mask)

  val_data = Data(sources[val_mask], destinations[val_mask], timestamps[val_mask],
                  edge_idxs[val_mask], labels[val_mask])
  test_data = Data(sources[test_mask], destinations[test_mask], timestamps[test_mask],
                   edge_idxs[test_mask], labels[test_mask])

  new_node_val_data = Data(sources[new_node_val_mask], destinations[new_node_val_mask],
                           timestamps[new_node_val_mask], edge_idxs[new_node_val_mask], labels[new_node_val_mask])
  new_node_test_data = Data(sources[new_node_test_mask], destinations[new_node_test_mask],
                            timestamps[new_node_test_mask], edge_idxs[new_node_test_mask], labels[new_node_test_mask])

  print("The dataset has {} interactions, involving {} different nodes".format(full_data.n_interactions,
                                                                              full_data.n_unique_nodes))
  print("The training dataset has {} interactions, involving {} different nodes".format(
    train_data.n_interactions, train_data.n_unique_nodes))
  print("The validation dataset has {} interactions, involving {} different nodes".format(
    val_data.n_interactions, val_data.n_unique_nodes))
  print("The test dataset has {} interactions, involving {} different nodes".format(
    test_data.n_interactions, test_data.n_unique_nodes))
  print("The new node validation dataset has {} interactions, involving {} different nodes".format(
    new_node_val_data.n_interactions, new_node_val_data.n_unique_nodes))
  print("The new node test dataset has {} interactions, involving {} different nodes".format(
    new_node_test_data.n_interactions, new_node_test_data.n_unique_nodes))
  print("{} nodes were used for the inductive testing, i.e. are never seen during training".format(
    len(new_test_node_set)))

  return node_features, edge_features, full_data, train_data, val_data, test_data, \
         new_node_val_data, new_node_test_data

def compute_time_statistics(sources, destinations, timestamps):
  last_timestamp_sources = dict()
  last_timestamp_dst = dict()
  all_timediffs_src = []
  all_timediffs_dst = []
  for k in range(len(sources)):
    source_id = sources[k]
    dest_id = destinations[k]
    c_timestamp = timestamps[k]
    if source_id not in last_timestamp_sources.keys():
      last_timestamp_sources[source_id] = 0
    if dest_id not in last_timestamp_dst.keys():
      last_timestamp_dst[dest_id] = 0
    all_timediffs_src.append(c_timestamp - last_timestamp_sources[source_id])
    all_timediffs_dst.append(c_timestamp - last_timestamp_dst[dest_id])
    last_timestamp_sources[source_id] = c_timestamp
    last_timestamp_dst[dest_id] = c_timestamp
  assert len(all_timediffs_src) == len(sources)
  assert len(all_timediffs_dst) == len(sources)
  mean_time_shift_src = np.mean(all_timediffs_src)
  std_time_shift_src = np.std(all_timediffs_src)
  mean_time_shift_dst = np.mean(all_timediffs_dst)
  std_time_shift_dst = np.std(all_timediffs_dst)

  return mean_time_shift_src, std_time_shift_src, mean_time_shift_dst, std_time_shift_dst
