# ensemble_preprocessing.py - CPU-only data preprocessing and pipeline creation
# STREAMING REFACTOR: EnhancedRemainingLOSDataset now stores index metadata only.
# Patient tensors are saved as individual .npy files and loaded on-demand via mmap.

import torch
import numpy as np
import pickle
from typing import List, Tuple, Dict, Optional, Union
import warnings
from torch.utils.data import Dataset
from collections import defaultdict
from functools import lru_cache
import gc
import argparse
import datetime
import os

def sparse_slice_patients(sparse_tensor: torch.Tensor, start_idx: int, end_idx: int) -> torch.Tensor:
    """Efficiently slice patients from sparse CSR tensor without converting to dense."""
    if not sparse_tensor.is_sparse_csr:
        raise ValueError("Input must be a CSR sparse tensor")
    
    crow_indices = sparse_tensor.crow_indices()
    col_indices = sparse_tensor.col_indices()
    values = sparse_tensor.values()
    
    start_ptr = crow_indices[start_idx].item()
    end_ptr = crow_indices[end_idx].item()
    
    sliced_col_indices = col_indices[start_ptr:end_ptr]
    sliced_values = values[start_ptr:end_ptr]
    sliced_crow_indices = crow_indices[start_idx:end_idx + 1] - start_ptr
    
    new_shape = (end_idx - start_idx, sparse_tensor.shape[1])
    sliced_sparse = torch.sparse_csr_tensor(
        crow_indices=sliced_crow_indices,
        col_indices=sliced_col_indices,
        values=sliced_values,
        size=new_shape,
        dtype=sparse_tensor.dtype,
        device=sparse_tensor.device
    )
    
    return sliced_sparse


# ---------------------------------------------------------------------------
# Module-level LRU cache for patient .npy files.
# Lives outside the class so it works correctly with multiprocessing DataLoader
# workers (each worker gets its own process and its own independent cache).
# ---------------------------------------------------------------------------
@lru_cache(maxsize=512)
def _cached_load_patient_npy(path: str) -> torch.Tensor:
    """Load a patient .npy file and cache the resulting tensor.

    The .copy() call materialises the mmap slice into a real numpy array before
    handing ownership to PyTorch, so the mmap file handle is not kept alive by
    the tensor.
    """
    return torch.from_numpy(np.load(path, mmap_mode=None).copy()).float()


class EnhancedRemainingLOSDataset(Dataset):
    """Improved dataset that properly segments hospital stays and focuses on recent history.

    Memory layout
    -------------
    *In-memory mode* (used during preprocessing):
        ``self._patient_tensors[global_patient_idx]`` holds each patient's
        full active-day feature matrix.  ``training_examples`` stores only
        lightweight scalar/index metadata (no tensor slices).

    *Streaming / disk mode* (used during training):
        ``self._patient_tensors`` is empty.  ``__getitem__`` loads the
        required patient slice from a per-patient ``.npy`` file on disk via
        :func:`_cached_load_patient_npy`.

    Use :meth:`save_to_disk` after preprocessing and :meth:`from_disk` to
    reconstruct a streaming-ready dataset for training.
    """

    def __init__(self, patient_data: List[torch.Tensor],
                 patient_targets: List[torch.Tensor],
                 active_masks: List[torch.Tensor],
                 adjacency_matrix_days: List[List[int]],
                 patient_global_indices: List[int],
                 mrn_list: List[str],
                 task_type: str = 'regression',
                 min_history_length: int = 1,
                 max_history_length: int = 14,
                 cutoff_date: int = None,
                 data_augmentation: bool = False,
                 target_smoothing: bool = True,
                 max_gap_days: int = 2,
                 min_stay_length: int = 0,
                 loss_cutoff_days: int = 10):

        self.training_examples: List[Dict] = []
        self.data_augmentation = data_augmentation
        self.target_smoothing = target_smoothing
        self.max_gap_days = max_gap_days
        self.min_stay_length = min_stay_length
        self.task_type = task_type
        self.loss_cutoff_days = loss_cutoff_days
        self.mrn_mapping = mrn_list

        # Patient tensors keyed by global patient index.
        # Populated during in-memory construction; cleared after save_to_disk().
        self._patient_tensors: Dict[int, torch.Tensor] = {}

        # Disk-mode state (populated by from_disk / _switch_to_disk_mode)
        self._data_dir: Optional[str] = None
        self._split: Optional[str] = None

        self._create_training_examples_with_stay_segmentation(
            patient_data, patient_targets, active_masks, adjacency_matrix_days,
            patient_global_indices,
            min_history_length, max_history_length, cutoff_date
        )

        print(f"Created {len(self.training_examples)} training examples from hospital stays")

    # ------------------------------------------------------------------
    # Internal construction helpers
    # ------------------------------------------------------------------

    def _segment_into_hospital_stays(self, active_data: torch.Tensor,
                                     active_targets: torch.Tensor,
                                     active_adj_days: List[int]) -> List[Dict]:
        """Segment patient data into individual hospital stays based on day gaps."""
        if len(active_data) == 0:
            return []

        stays = []
        current_stay_start = 0

        for i in range(1, len(active_adj_days)):
            day_gap = active_adj_days[i] - active_adj_days[i - 1]

            if day_gap > self.max_gap_days:
                stay_length = i - current_stay_start

                if stay_length >= self.min_stay_length:
                    stays.append({
                        'data': active_data[current_stay_start:i],
                        'targets': active_targets[current_stay_start:i],
                        'adj_days': active_adj_days[current_stay_start:i],
                        'start_day': active_adj_days[current_stay_start],
                        'end_day': active_adj_days[i - 1],
                        'length': stay_length,
                        'offset': current_stay_start,  # position within active_data
                    })

                current_stay_start = i

        # Last stay
        final_stay_length = len(active_adj_days) - current_stay_start
        if final_stay_length >= self.min_stay_length:
            stays.append({
                'data': active_data[current_stay_start:],
                'targets': active_targets[current_stay_start:],
                'adj_days': active_adj_days[current_stay_start:],
                'start_day': active_adj_days[current_stay_start],
                'end_day': active_adj_days[-1],
                'length': final_stay_length,
                'offset': current_stay_start,
            })

        return stays

    def _create_training_examples_with_stay_segmentation(
            self, patient_data, patient_targets, active_masks, adjacency_matrix_days,
            patient_global_indices, min_history_length, max_history_length, cutoff_date):
        """Create training examples by segmenting into individual hospital stays."""

        for local_patient_idx, (data, targets, mask, adj_days) in enumerate(
                zip(patient_data, patient_targets, active_masks, adjacency_matrix_days)):

            global_patient_idx = patient_global_indices[local_patient_idx]

            # Apply cutoff date filter
            if cutoff_date is not None:
                valid_indices = [i for i, day in enumerate(adj_days) if day <= cutoff_date]
                if len(valid_indices) == 0:
                    continue
                last_valid = max(valid_indices)
                data = data[:last_valid + 1]
                targets = targets[:last_valid + 1]
                mask = mask[:last_valid + 1]
                adj_days = adj_days[:last_valid + 1]

            # Filter to active days
            active_data = data[mask]
            active_targets = targets[mask]
            active_adj_days = [adj_days[i] for i in range(len(adj_days)) if mask[i]]

            if len(active_data) < min_history_length:
                continue

            # KEY CHANGE: store the full active sequence for this patient so we
            # can later save it to disk and slice it on demand in __getitem__.
            self._patient_tensors[global_patient_idx] = active_data

            # Segment into hospital stays
            hospital_stays = self._segment_into_hospital_stays(
                active_data, active_targets, active_adj_days
            )

            for stay_idx, stay in enumerate(hospital_stays):
                self._create_examples_for_single_stay(
                    stay, global_patient_idx, stay_idx,
                    stay['offset'],   # absolute position of stay within active_data
                    min_history_length, max_history_length
                )

    def _create_examples_for_single_stay(self, stay: Dict, patient_idx: int,
                                         stay_idx: int, stay_offset: int,
                                         min_history_length: int, max_history_length: int):
        """Create training examples for a single hospital stay.

        Stores absolute indices into the patient's active sequence rather than
        tensor slices, keeping ``training_examples`` fully serialisable without
        large tensor payloads.
        """
        stay_data = stay['data']
        stay_targets = stay['targets']
        stay_adj_days = stay['adj_days']

        if len(stay_targets) == 0:
            return

        for current_step in range(min_history_length, len(stay_data) + 1):
            loss_mask = 1.0 if current_step <= self.loss_cutoff_days else 0.0
            target_idx = current_step - 1

            if target_idx >= len(stay_targets):
                continue

            original_target = stay_targets[target_idx]
            if hasattr(original_target, 'item'):
                target_value = original_target.item()
            else:
                target_value = float(original_target)

            # Optional smoothing for regression
            if (self.task_type == 'regression' and
                    hasattr(self, 'target_smoothing') and
                    self.target_smoothing and
                    current_step > 1):
                prev_target_idx = current_step - 2
                if 0 <= prev_target_idx < len(stay_targets):
                    prev_target = stay_targets[prev_target_idx]
                    prev_value = (prev_target.item()
                                  if hasattr(prev_target, 'item') else float(prev_target))
                    target_value = 0.8 * target_value + 0.2 * prev_value

            history_start = max(0, current_step - max_history_length)
            history_end = current_step

            history_adj_days = stay_adj_days[history_start:history_end]
            sequence_length = history_end - history_start

            if sequence_length >= min_history_length:
                # Absolute indices into the patient's full active-day sequence
                abs_start = stay_offset + history_start
                abs_end = stay_offset + history_end

                example = {
                    # Index metadata — NO tensor payloads
                    'global_patient_idx': patient_idx,
                    'abs_history_start': abs_start,
                    'abs_history_end': abs_end,
                    # Scalar metadata
                    'actual_seq_len': sequence_length,
                    'history_adj_days': history_adj_days,
                    'remaining_los': target_value,
                    'current_step': current_step,
                    'loss_mask': loss_mask,
                    'total_los': len(stay_data),
                    'patient_idx': patient_idx,  # kept for burden cache lookup
                    'mrn': self.mrn_mapping[patient_idx],
                    'stay_idx': stay_idx,
                    'stay_start_day': stay['start_day'],
                    'stay_end_day': stay['end_day'],
                    'target_date': (stay_adj_days[current_step - 1]
                                    if current_step - 1 < len(stay_adj_days) else None),
                }

                self.training_examples.append(example)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.training_examples)

    def __getitem__(self, idx):
        example = self.training_examples[idx]
        global_idx = example['global_patient_idx']
        abs_start = example['abs_history_start']
        abs_end = example['abs_history_end']

        if self._data_dir is None:
            # In-memory mode: slice directly from the stored tensor
            patient_tensor = self._patient_tensors[global_idx]
            features = patient_tensor[abs_start:abs_end]
        else:
            # Streaming / disk mode: load from cached .npy file
            features = self._load_patient_slice_from_disk(global_idx, abs_start, abs_end)

        if self.data_augmentation and np.random.rand() < 0.1:
            features = features + torch.randn_like(features) * 0.01

        return {
            'data': features,
            'targets': torch.tensor([example['remaining_los']], dtype=torch.float),
            'loss_mask': torch.tensor([example['loss_mask']], dtype=torch.float),
            'adjacency_indices': example['history_adj_days'],
            'patient_idx': example['patient_idx'],
            'seq_len': example['actual_seq_len'],
            'current_step': example['current_step'],
            'total_los': torch.tensor(example['total_los'], dtype=torch.float),
            'target_date': example['target_date'],
            'stay_idx': example['stay_idx'],
            'stay_start_day': example['stay_start_day'],
            'stay_end_day': example['stay_end_day'],
            'mrn': example['mrn'],
        }

    # ------------------------------------------------------------------
    # Disk helpers
    # ------------------------------------------------------------------

    def _load_patient_slice_from_disk(self, global_patient_idx: int,
                                      start: int, end: int) -> torch.Tensor:
        path = os.path.join(
            self._data_dir, self._split, 'patients', f'{global_patient_idx}.npy'
        )
        patient_tensor = _cached_load_patient_npy(path)
        return patient_tensor[start:end]

    # ------------------------------------------------------------------
    # Streaming save / load
    # ------------------------------------------------------------------

    def save_to_disk(self, output_dir: str, split: str) -> None:
        """Persist patient tensors and index metadata to *output_dir/split/*.

        After saving, ``_patient_tensors`` is cleared to reclaim memory.
        """
        split_dir = os.path.join(output_dir, split)
        patients_dir = os.path.join(split_dir, 'patients')
        os.makedirs(patients_dir, exist_ok=True)

        print(f"  [{split}] Saving {len(self._patient_tensors)} patient tensors ...")
        for global_idx, tensor in self._patient_tensors.items():
            np.save(os.path.join(patients_dir, f'{global_idx}.npy'),
                    tensor.numpy().astype(np.float32))

        # Metadata: list of pure-Python dicts (no tensors)
        metadata = []
        for ex in self.training_examples:
            metadata.append({k: v for k, v in ex.items()})

        with open(os.path.join(split_dir, 'metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"  [{split}] Saved {len(metadata)} example metadata entries.")

        # Free in-memory tensors — they are no longer needed
        self._patient_tensors.clear()
        gc.collect()
        print(f"  [{split}] In-memory patient tensors cleared.")

    @classmethod
    def from_disk(cls, data_dir: str, split: str,
                  task_type: str = 'regression',
                  data_augmentation: bool = False,
                  target_smoothing: bool = True,
                  max_gap_days: int = 2,
                  min_stay_length: int = 0,
                  loss_cutoff_days: int = 10) -> 'EnhancedRemainingLOSDataset':
        """Construct a streaming dataset from a directory saved by :meth:`save_to_disk`.

        Only the lightweight metadata pickle is loaded into memory.  Patient
        tensors are fetched from disk on demand inside ``__getitem__``.
        """
        split_dir = os.path.join(data_dir, split)
        metadata_path = os.path.join(split_dir, 'metadata.pkl')

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"No metadata found at {metadata_path}. "
                "Run preprocessing with save_streaming_pipeline() first."
            )

        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)

        # Bypass __init__ — we are reconstructing from disk, not from raw data
        instance = cls.__new__(cls)
        instance.training_examples = metadata
        instance.data_augmentation = data_augmentation
        instance.target_smoothing = target_smoothing
        instance.max_gap_days = max_gap_days
        instance.min_stay_length = min_stay_length
        instance.task_type = task_type
        instance.loss_cutoff_days = loss_cutoff_days
        instance.mrn_mapping = None       # MRN is already baked into each example
        instance._patient_tensors = {}    # Not used in disk mode
        instance._data_dir = data_dir
        instance._split = split

        print(f"Loaded streaming dataset [{split}]: {len(metadata):,} examples "
              f"(patient tensors will be loaded on demand from {split_dir}/patients/)")
        return instance


# ---------------------------------------------------------------------------
# Pipeline save / load
# ---------------------------------------------------------------------------

def save_streaming_pipeline(pipeline_data: dict, output_dir: str) -> None:
    """Save a preprocessing pipeline to a streaming-compatible directory tree.

    Directory layout::

        output_dir/
          config.pkl          – model_config, input_size, num_providers
          burden_cache.pkl    – precomputed burden dict (usually small, ~tens of MB)
          train/
            patients/
              <global_idx>.npy  – float32 array, shape (T_patient, input_size)
              ...
            metadata.pkl        – list of pure-Python example dicts
          val/   (same)
          test/  (same)

    After each split is saved, the in-memory patient tensors in the dataset
    object are cleared to reclaim RAM.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Lightweight config ---
    config = {
        'model_config': pipeline_data['model_config'],
        'input_size': pipeline_data['input_size'],
        'num_providers': pipeline_data['num_providers'],
    }
    with open(os.path.join(output_dir, 'config.pkl'), 'wb') as f:
        pickle.dump(config, f, protocol=pickle.HIGHEST_PROTOCOL)

    # --- Burden cache (typically tens of MB) ---
    print("Saving burden cache ...")
    with open(os.path.join(output_dir, 'burden_cache.pkl'), 'wb') as f:
        pickle.dump(pipeline_data['burden_cache'], f, protocol=pickle.HIGHEST_PROTOCOL)

    # --- Per-split patient tensors + metadata ---
    for split in ('train', 'val', 'test'):
        ds = pipeline_data[f'{split}_dataset']
        print(f"Saving {split} split ...")
        ds.save_to_disk(output_dir, split)

    print(f"\nStreaming pipeline saved to: {output_dir}")
    print("You can now point abstain.py at this directory with --pipeline.")


def load_streaming_pipeline(data_dir: str,
                             data_augmentation_train: bool = True) -> dict:
    """Load a streaming pipeline produced by :func:`save_streaming_pipeline`.

    Returns a dict with the same keys as the original ``pipeline_data`` dict
    (``train_dataset``, ``val_dataset``, ``test_dataset``, ``burden_cache``,
    ``model_config``, ``input_size``, ``num_providers``), but datasets are
    streaming — they load patient tensors from disk on demand.
    """
    config_path = os.path.join(data_dir, 'config.pkl')
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"{config_path} not found.  Is '{data_dir}' a streaming pipeline directory?"
        )

    with open(config_path, 'rb') as f:
        config = pickle.load(f)

    with open(os.path.join(data_dir, 'burden_cache.pkl'), 'rb') as f:
        burden_cache = pickle.load(f)

    model_config = config['model_config']

    def _ds(split, augment, smoothing, cutoff):
        return EnhancedRemainingLOSDataset.from_disk(
            data_dir, split,
            task_type=model_config['task_type'],
            data_augmentation=augment,
            target_smoothing=smoothing,
            loss_cutoff_days=cutoff,
        )

    train_ds = _ds('train',
                   augment=data_augmentation_train,
                   smoothing=model_config.get('target_smoothing', True),
                   cutoff=model_config.get('train_loss_cutoff', 1000))
    val_ds   = _ds('val',   augment=False, smoothing=False,
                   cutoff=model_config.get('eval_loss_cutoff', 10))
    test_ds  = _ds('test',  augment=False, smoothing=False,
                   cutoff=model_config.get('eval_loss_cutoff', 10))

    return {
        'train_dataset': train_ds,
        'val_dataset':   val_ds,
        'test_dataset':  test_ds,
        'burden_cache':  burden_cache,
        'model_config':  model_config,
        'input_size':    config['input_size'],
        'num_providers': config['num_providers'],
    }


# ---------------------------------------------------------------------------
# Data transformation
# ---------------------------------------------------------------------------

def transform_data_with_proper_day_indexing(features: List[torch.Tensor],
                                             targets: List[torch.Tensor],
                                             mat_array: List[torch.Tensor],
                                             max_sequence_length: int = 100) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[List[int]], List[int]]:
    """Transform data while preserving actual day indices (not offset)."""

    num_days = len(features)
    num_patients = features[0].shape[0]

    print("Processing patients individually with proper day indexing...")

    patient_data = []
    patient_targets = []
    patient_masks = []
    patient_adjacency_days = []
    patient_global_indices = []

    for patient_idx in range(num_patients):
        active_features = []
        active_targets_list = []
        mat_days = []

        for day_idx in range(num_days):
            if features[day_idx].is_sparse_csr:
                patient_features = sparse_slice_patients(features[day_idx], patient_idx, patient_idx + 1)
                patient_features = patient_features.to_dense().squeeze(0)
            else:
                patient_features = features[day_idx][patient_idx]

            if torch.any(patient_features != 0):
                active_features.append(patient_features)

                if targets[day_idx].dim() > 0:
                    patient_target = targets[day_idx][patient_idx]
                else:
                    patient_target = targets[day_idx]
                active_targets_list.append(patient_target)

                mat_days.append(day_idx)

                if len(active_features) >= max_sequence_length:
                    break

        if len(active_features) > 0:
            patient_seq_tensor = torch.stack(active_features)
            patient_target_tensor = torch.stack(active_targets_list)
            patient_mask_tensor = torch.ones(len(active_features), dtype=torch.bool)

            patient_data.append(patient_seq_tensor)
            patient_targets.append(patient_target_tensor)
            patient_masks.append(patient_mask_tensor)
            patient_adjacency_days.append(mat_days)
            patient_global_indices.append(patient_idx)

        if patient_idx % 500 == 0:
            gc.collect()
            if patient_idx > 0:
                print(f"Processed {patient_idx} patients...")

    print(f"Processed {len(patient_data)} patients with active sequences")
    return patient_data, patient_targets, patient_masks, patient_adjacency_days, patient_global_indices


# ---------------------------------------------------------------------------
# Burden precomputation
# ---------------------------------------------------------------------------

def precompute_all_burden_features(patient_data: List[torch.Tensor],
                                    patient_adjacency_days: List[List[int]],
                                    patient_global_indices: List[int],
                                    adjacency_matrices: List[torch.Tensor],
                                    burden_clusters: np.ndarray,
                                    num_providers: int,
                                    burden_aggregation: str = 'cluster_weighted',
                                    device: str = 'cpu') -> Dict[Tuple[int, int], torch.Tensor]:
    """Precompute ALL burden features for all patient-day combinations on CPU."""
    print("Precomputing burden features for all patient-day combinations...")

    burden_cache = {}

    provider_embedding = None
    burden_projection = None

    if burden_aggregation == 'weighted_sum':
        provider_weights = torch.randn(num_providers, device=device) * 0.1
    elif burden_aggregation == 'learned_embedding':
        provider_embedding = torch.nn.Embedding(num_providers, 32).to(device)
        burden_projection = torch.nn.Linear(32, 1).to(device)
    elif burden_aggregation == 'cluster_weighted':
        provider_weights = torch.randn(num_providers, device=device) * 0.1

    adj_mats_device = [adj.to(device) for adj in adjacency_matrices]

    total_combinations = sum(len(days) for days in patient_adjacency_days)
    processed = 0

    for local_patient_idx, adj_days in enumerate(patient_adjacency_days):
        global_patient_idx = patient_global_indices[local_patient_idx]

        for seq_pos, day_idx in enumerate(adj_days):
            if day_idx >= len(adj_mats_device):
                continue

            try:
                adj_matrix = adj_mats_device[day_idx]
                burden_value = _calculate_single_burden_optimized(
                    adj_matrix, global_patient_idx, provider_weights, burden_clusters,
                    provider_embedding if burden_aggregation == 'learned_embedding' else None,
                    burden_projection if burden_aggregation == 'learned_embedding' else None,
                    burden_aggregation, device
                )

                if processed == 0:
                    print(f"\n*** PREPROCESSOR VERIFICATION ***")
                    print(f"Shape of first computed burden_value: {burden_value.shape}")
                    print(f"*********************************\n")

                burden_cache[(global_patient_idx, day_idx)] = burden_value.cpu()

            except Exception as e:
                print(f"FATAL: Could not compute burden for patient {global_patient_idx}, day {day_idx}: {e}")
                raise e

            processed += 1
            if processed % 10000 == 0:
                print(f"Processed {processed}/{total_combinations} patient-day combinations...")

    print(f"Precomputed {len(burden_cache)} burden features")
    return burden_cache


def _calculate_single_burden_optimized(adj_matrix: torch.Tensor,
                                        patient_idx: int,
                                        provider_weights: torch.Tensor,
                                        burden_clusters: np.ndarray,
                                        provider_embedding: torch.nn.Module,
                                        burden_projection: torch.nn.Module,
                                        burden_aggregation: str,
                                        device: str) -> torch.Tensor:
    """Optimized single burden calculation."""

    try:
        if adj_matrix.is_sparse_csr:
            patient_connections = sparse_slice_patients(adj_matrix, patient_idx, patient_idx + 1)
            patient_connections = patient_connections.to_dense().squeeze()
            provider_loads = adj_matrix.sum(dim=0, keepdim=True).to_dense().squeeze(0)
        else:
            patient_connections = adj_matrix[patient_idx]
            provider_loads = adj_matrix.sum(dim=0)

        if burden_aggregation == 'weighted_sum':
            weighted_burden = provider_weights * provider_loads
            burden_value = torch.sum(patient_connections * weighted_burden)

        elif burden_aggregation == 'learned_embedding':
            active_providers = torch.nonzero(patient_connections, as_tuple=True)[0]
            if len(active_providers) > 0:
                provider_embeds = provider_embedding(active_providers)
                provider_burdens = burden_projection(provider_embeds).squeeze()
                provider_loads_active = provider_loads[active_providers]
                burden_value = torch.sum(provider_burdens * provider_loads_active)
            else:
                burden_value = torch.tensor(0.0, device=device)

        elif burden_aggregation == 'cluster_weighted':
            weighted_burden = provider_weights * provider_loads
            burden_clusters_tensor = torch.from_numpy(burden_clusters).float().to(device)
            clustered_burdens = torch.matmul(weighted_burden.unsqueeze(0), burden_clusters_tensor)
            burden_value = clustered_burdens.squeeze()

        else:
            burden_value = torch.sum(patient_connections * provider_loads)

        return burden_value + 1e-8

    except Exception as e:
        print(f"FATAL in _calculate_single_burden_optimized for patient {patient_idx}: {e}")
        raise e


# ---------------------------------------------------------------------------
# Temporal split creation
# ---------------------------------------------------------------------------

def create_validated_temporal_split(patient_data, patient_targets, patient_masks,
                                     patient_adjacency_days, patient_global_indices,
                                     mat_array, config,
                                     train_end_date, test_start_date, test_end_date,
                                     val_start_date, val_end_date, nodelist):
    """Create temporally split datasets with comprehensive validation."""

    print(f"Total adjacency matrices available: {len(mat_array)}")
    print(f"Train period: 0 to {train_end_date}")
    print(f"Test period: {test_start_date} to {test_end_date}")

    def filter_and_validate_data(min_date=None, max_date=None, split_name=""):
        filtered_data = []
        filtered_targets = []
        filtered_masks = []
        filtered_adj_days = []
        filtered_global_indices = []

        all_adj_indices = set()
        patients_kept = 0

        for local_idx, (data, targets, mask, adj_days) in enumerate(
                zip(patient_data, patient_targets, patient_masks, patient_adjacency_days)):

            global_idx = patient_global_indices[local_idx]

            valid_indices = []
            for i, day in enumerate(adj_days):
                if min_date is not None and day < min_date:
                    continue
                if max_date is not None and day > max_date:
                    continue
                valid_indices.append(i)
                all_adj_indices.add(day)

            if len(valid_indices) > 0:
                filtered_data.append(data[valid_indices])
                filtered_targets.append(targets[valid_indices])
                filtered_masks.append(mask[valid_indices])
                filtered_adj_days.append([adj_days[i] for i in valid_indices])
                filtered_global_indices.append(global_idx)
                patients_kept += 1

        max_adj_idx = max(all_adj_indices) if all_adj_indices else -1
        min_adj_idx = min(all_adj_indices) if all_adj_indices else -1

        print(f"{split_name} split:")
        print(f"  Patients: {patients_kept}/{len(patient_data)}")
        print(f"  Adjacency indices range: {min_adj_idx} to {max_adj_idx}")
        print(f"  Max adjacency matrix available: {len(mat_array)-1}")

        if max_adj_idx >= len(mat_array):
            raise ValueError(f"{split_name}: Max adjacency index {max_adj_idx} >= available matrices {len(mat_array)}")

        return (filtered_data, filtered_targets, filtered_masks,
                filtered_adj_days, filtered_global_indices, all_adj_indices)

    (train_data, train_targets, train_masks, train_adj_days,
     train_global_indices, train_indices) = filter_and_validate_data(
        min_date=None, max_date=train_end_date, split_name="Training"
    )

    (val_data, val_targets, val_masks, val_adj_days,
     val_global_indices, val_indices) = filter_and_validate_data(
        min_date=val_start_date, max_date=val_end_date, split_name="Validation"
    )

    (test_data, test_targets, test_masks, test_adj_days,
     test_global_indices, test_indices) = filter_and_validate_data(
        min_date=test_start_date, max_date=test_end_date, split_name="Test"
    )

    train_val_overlap = train_indices & val_indices
    val_test_overlap = val_indices & test_indices
    train_test_overlap = train_indices & test_indices
    if train_val_overlap or val_test_overlap or train_test_overlap:
        print(f"WARNING: Temporal overlap found!")
        if train_val_overlap: print(f"  Train/Val overlap: {len(train_val_overlap)} days")
        if val_test_overlap:  print(f"  Val/Test overlap: {len(val_test_overlap)} days")
    else:
        print("✓ No temporal overlap between training and test splits")

    train_dataset = EnhancedRemainingLOSDataset(
        train_data, train_targets, train_masks, train_adj_days,
        train_global_indices, nodelist,
        task_type=config['task_type'],
        min_history_length=config['min_history_length'],
        max_history_length=config['max_history_length'],
        cutoff_date=None,
        data_augmentation=config.get('data_augmentation', True),
        target_smoothing=config.get('target_smoothing', True),
        loss_cutoff_days=config.get('train_loss_cutoff', 1000)
    )

    val_dataset = EnhancedRemainingLOSDataset(
        val_data, val_targets, val_masks, val_adj_days,
        val_global_indices, nodelist,
        task_type=config['task_type'],
        min_history_length=config['min_history_length'],
        max_history_length=config['max_history_length'],
        cutoff_date=None,
        data_augmentation=False,
        target_smoothing=False,
        loss_cutoff_days=config.get('eval_loss_cutoff', 10)
    )

    test_dataset = EnhancedRemainingLOSDataset(
        test_data, test_targets, test_masks, test_adj_days,
        test_global_indices, nodelist,
        task_type=config['task_type'],
        min_history_length=1,
        max_history_length=config['max_history_length'],
        cutoff_date=None,
        loss_cutoff_days=config.get('eval_loss_cutoff', 10)
    )

    print(f"\nFinal dataset sizes:")
    print(f"  Train: {len(train_dataset):,} examples")
    print(f"  Val:   {len(val_dataset):,} examples")
    print(f"  Test:  {len(test_dataset):,} examples")

    return train_dataset, val_dataset, test_dataset


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def create_preprocessing_pipeline(features, targets, mat_array, burden_clusters,
                                   train_end_date, test_start_date, test_end_date,
                                   val_start_date, val_end_date,
                                   model_config, nodelist,
                                   need_to_transform=True,
                                   load_filepath=None, save_filepath=None):
    """Create preprocessing pipeline and save all necessary data."""

    print("Creating preprocessing pipeline...")

    if need_to_transform:
        try:
            print("Transforming data...")
            (patient_data, patient_targets, patient_masks,
             patient_adjacency_days, patient_global_indices) = \
                transform_data_with_proper_day_indexing(features, targets, mat_array,
                                                        model_config['max_sequence_length'])
            with open(save_filepath, 'wb') as f:
                pickle.dump((patient_data, patient_targets, patient_masks,
                             patient_adjacency_days, patient_global_indices), f)
        except Exception:
            raise Exception('No features/targets/mat_array provided but need_to_transform was set to True')
    else:
        try:
            with open(load_filepath, 'rb') as f:
                (patient_data, patient_targets, patient_masks,
                 patient_adjacency_days, patient_global_indices) = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError('This file does not exist, data needs to be transformed and saved there')

    print("Converting adjacency matrices...")
    if hasattr(mat_array[0], 'toarray'):
        adj_mats = [torch.sparse_csr_tensor(
            crow_indices=torch.from_numpy(adj.indptr),
            col_indices=torch.from_numpy(adj.indices),
            values=torch.from_numpy(adj.data),
            size=adj.shape, dtype=torch.float
        ) for adj in mat_array]
    else:
        adj_mats = mat_array

    burden_cache = {}
    if model_config['include_burden']:
        cache_file = f'burden_cache_{model_config["task_type"]}.pkl'

        try:
            print(f"Loading burden cache from {cache_file}...")
            with open(cache_file, 'rb') as f:
                burden_cache = pickle.load(f)
            print(f"Loaded {len(burden_cache)} precomputed burden features")
        except FileNotFoundError:
            print("No existing burden cache found, computing on CPU...")
            burden_cache = precompute_all_burden_features(
                patient_data, patient_adjacency_days, patient_global_indices,
                adj_mats, burden_clusters,
                adj_mats[0].shape[1], model_config['burden_aggregation'], device='cpu'
            )
            print(f"Saving burden cache to {cache_file}...")
            with open(cache_file, 'wb') as f:
                pickle.dump(burden_cache, f)

    print("Creating datasets...")
    train_dataset, val_dataset, test_dataset = create_validated_temporal_split(
        patient_data, patient_targets, patient_masks, patient_adjacency_days,
        patient_global_indices,
        mat_array, model_config, train_end_date, test_start_date, test_end_date,
        val_start_date, val_end_date, nodelist
    )

    all_targets = torch.cat(patient_targets)
    print(f"\n[DEBUG] Max Target Value in Dataset: {all_targets.max().item()}")
    print(f"[DEBUG] Count of Targets > 10: {(all_targets > 10).sum().item()}")

    pipeline_data = {
        'train_dataset':  train_dataset,
        'val_dataset':    val_dataset,
        'test_dataset':   test_dataset,
        'adj_mats':       adj_mats,
        'burden_cache':   burden_cache,
        'model_config':   model_config,
        'input_size':     features[0].shape[1],
        'num_providers':  adj_mats[0].shape[1],
        'burden_clusters': burden_clusters,
    }

    return pipeline_data


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--task_type",
                        help="Input either 'classification' for binary classification or something else for regression",
                        type=str, default='regression',
                        choices=['regression', 'classification', 'multiclass'])
    parser.add_argument("-d", "--data_clean",
                        help="Input 'True' to regenerate data preprocessing",
                        type=bool, default=False)
    parser.add_argument("-b", "--burden_bool",
                        help="Input 'True' to use burden as feature, 'False' to not use it",
                        type=bool, default=True)
    args = parser.parse_args()

    task_type = args.task_type
    print(f"Running preprocessing for task type: {task_type}, data preprocessing: {args.data_clean}")

    with open('new_data/features_targets_binary_mat_array_UNCAPPED_JOINT_2026-03-24_FINAL.pkl', 'rb') as f:
        features, targets, binary, multiclass, mat_array, wid_cluster_mat, long_stay, nodelist = pickle.load(f)

    if not features[0].is_sparse_csr:
        features = [A.to_sparse_csr() for A in features]

    test_offset = 365
    val_offset = 180

    train_end_date  = len(features) - test_offset - val_offset - 1
    val_start_date  = len(features) - test_offset - val_offset
    val_end_date    = len(features) - test_offset - 1
    test_start_date = len(features) - test_offset
    test_end_date   = len(features) - 1

    model_config = {
        'hidden_size': 256,
        'num_layers': 0,
        'dropout': 0.3,
        'include_burden': args.burden_bool,
        'burden_aggregation': 'cluster_weighted',
        'use_attention': True,
        'target_smoothing': True,
        'data_augmentation': True,
        'task_type': task_type,
        'max_sequence_length': 1000,
        'min_history_length': 1,
        'max_history_length': 10,
        'use_layer_norm': True,
        'train_loss_cutoff': 1000,
        'eval_loss_cutoff': 10,
    }

    if model_config['task_type'] == 'classification':
        print(f"Binary targets shape: {binary[0].shape}")
        print(f"Binary target values: {torch.unique(binary[0])}")
        targets = long_stay
    elif model_config['task_type'] == 'multiclass':
        print(f"Multiclass targets shape: {multiclass[0].shape}")
        print(f"Multiclass target values: {torch.unique(binary[0])}")
        targets = multiclass

    pipeline_data = create_preprocessing_pipeline(
        features=features,
        targets=targets,
        mat_array=mat_array,
        burden_clusters=wid_cluster_mat,
        train_end_date=train_end_date,
        test_start_date=test_start_date,
        test_end_date=test_end_date,
        val_start_date=val_start_date,
        val_end_date=val_end_date,
        model_config=model_config,
        nodelist=nodelist,
        need_to_transform=args.data_clean,
        load_filepath=f'new_data/transformed_data_by_time_{task_type}.pkl' if not args.data_clean else None,
        save_filepath=f'new_data/transformed_data_by_time_{task_type}.pkl' if args.data_clean else None,
    )

    # --- STREAMING SAVE (replaces single 124 GB pickle) ---
    streaming_dir = (
        f'streaming_directory/streaming_{datetime.date.today()}_{task_type}_COMPLETE'
    )
    print(f"\nSaving streaming pipeline to {streaming_dir} ...")
    save_streaming_pipeline(pipeline_data, streaming_dir)

    print(f"\nPreprocessing completed!")
    print(f"Streaming pipeline directory: {streaming_dir}")
    print(f"Training examples:   {len(pipeline_data['train_dataset']):,}")
    print(f"Validation examples: {len(pipeline_data['val_dataset']):,}")
    print(f"Test examples:       {len(pipeline_data['test_dataset']):,}")
    print(f"Burden cache entries:{len(pipeline_data['burden_cache']):,}")
    print(f"\nTo train, run:  python abstain.py --pipeline {streaming_dir}")


if __name__ == "__main__":
    main()