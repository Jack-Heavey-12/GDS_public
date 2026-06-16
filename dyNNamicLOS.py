import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
import argparse
import pickle
import numpy as np
from functools import partial
import datetime
import gc
import os
import random


def seed_everything(seed: int = 42):
    """Seed all sources of randomness for reproducible runs.

    Note: CUBLAS_WORKSPACE_CONFIG must be set BEFORE any CUDA context is created.
    We set it here, but also export it from the SLURM script for safety.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # required for deterministic CUBLAS GEMM

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # cuDNN determinism (covers conv ops, not all ops)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Global deterministic-algorithms switch. warn_only=True so ops without a
    # deterministic implementation (rare in this model) warn rather than crash.
    # Set to False to hard-fail instead if you want to hunt down stragglers.
    torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init_fn(worker_id):
    """Ensure each DataLoader worker gets a unique but deterministic seed.

    torch.initial_seed() is set per-worker by the DataLoader's generator,
    so this gives deterministic-but-distinct seeds across workers and across
    epochs (PyTorch advances the generator each epoch).
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

from sklearn.metrics import (
	accuracy_score, precision_score, recall_score, f1_score,
	classification_report, mean_absolute_error, roc_curve, precision_recall_curve,
	roc_auc_score, average_precision_score
)
import matplotlib.pyplot as plt

from streaming_preprocessing import EnhancedRemainingLOSDataset, load_streaming_pipeline

# --- 1. ROBUST COLLATE FUNCTION ---
def robust_collate_fn(batch, burden_cache=None):
	batch = [b for b in batch if b is not None]
	if len(batch) == 0:
		return None

	batch.sort(key=lambda x: x['seq_len'], reverse=True)

	sequences    = [item['data']        for item in batch]
	targets      = [item['targets']     for item in batch]
	pat_idxs     = [item['patient_idx'] for item in batch]
	total_los_list = [item['total_los'] for item in batch]
	current_days = torch.tensor([item['current_step'] for item in batch], dtype=torch.long)

	burden_list = []
	for item in batch:
		b_vec = burden_cache.get((item['patient_idx'], item['target_date'])) if burden_cache else None
		if b_vec is None:
			b_vec = torch.zeros(6)
		elif isinstance(b_vec, np.ndarray):
			b_vec = torch.from_numpy(b_vec).float()
		burden_list.append(b_vec)

	burden_tensor = torch.stack(burden_list)
	lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)

	padded_seqs    = pad_sequence(sequences,  batch_first=True, padding_value=0.0)
	padded_targets = pad_sequence(targets,    batch_first=True, padding_value=-1.0)
	total_los_stacked = torch.stack(total_los_list)

	max_len = padded_seqs.size(1)
	mask = (torch.arange(max_len)[None, :] < lengths[:, None]).float()

	return padded_seqs, padded_targets, burden_tensor, pat_idxs, lengths, mask, total_los_stacked, current_days


# --- LOSS FUNCTIONS ---
def expected_routing_loss(gk_logits, spec_preds, total_los, threshold, fixed_alpha):
	"""
	MoE-style Expected Cost Routing based on TOTAL Length of Stay.
	"""
	probs = F.softmax(gk_logits, dim=1)
	
	# Clip the true Total LOS to the threshold (e.g., max 7.0 or 10.0)
	total_los_clipped = torch.clamp(total_los, max=threshold)
	
	# Cost 0: Specialist Error (MAE on Total LOS)
	cost_short = torch.abs(spec_preds - total_los_clipped)
	
	# Cost 1: Long Stay Default Error
	# If true total >= threshold, error is 0. If true total < threshold, error is the difference.
	cost_long = torch.abs(threshold - total_los_clipped)
	
	# Cost 2: Abstention Penalty (Fixed days of error)
	cost_abstain = torch.full_like(cost_short, fixed_alpha)
	
	# Expected value of the error
	expected_cost = (probs[:, 0] * cost_short) + (probs[:, 1] * cost_long) + (probs[:, 2] * cost_abstain)
	
	return expected_cost.mean(), cost_short.mean()


# --- 2. JOINT MODEL (DUAL-TRACK ARCHITECTURE) ---
class JointPatientRNN(nn.Module):
	def __init__(self, input_size, hidden_size, icd_indices=(75, 1699),
				 burden_dim=6, dropout=0.3, num_layers=2):
		super(JointPatientRNN, self).__init__()
		self.icd_start, self.icd_end = icd_indices
		self.burden_dim = burden_dim

		# Mask buffer (Only applied to the Specialist track)
		icd_mask = torch.ones(input_size)
		icd_mask[icd_indices[0]:icd_indices[1]] = 0.0
		self.register_buffer('icd_mask', icd_mask)

		# --- TRACK A: GATEKEEPER (Sees Everything) ---
		self.embedding_gk = nn.Sequential(
			nn.Linear(input_size, hidden_size),
			nn.LayerNorm(hidden_size),
			nn.ReLU(),
			nn.Dropout(dropout)
		)
		self.rnn_gk = nn.LSTM(
			input_size=hidden_size, hidden_size=hidden_size,
			num_layers=num_layers, batch_first=True,
			dropout=dropout if num_layers > 1 else 0
		)
		self.gatekeeper_head = nn.Sequential(
			nn.Linear(hidden_size + burden_dim, hidden_size // 2),
			nn.ReLU(),
			nn.Linear(hidden_size // 2, 3)
		)

		# --- TRACK B: SPECIALIST (Blind to ICDs) ---
		self.embedding_spec = nn.Sequential(
			nn.Linear(input_size, hidden_size),
			nn.LayerNorm(hidden_size),
			nn.ReLU(),
			nn.Dropout(dropout)
		)
		self.rnn_spec = nn.LSTM(
			input_size=hidden_size, hidden_size=hidden_size,
			num_layers=num_layers, batch_first=True,
			dropout=dropout if num_layers > 1 else 0
		)
		self.specialist_head = nn.Sequential(
			nn.Linear(hidden_size + self.burden_dim, hidden_size // 2),
			nn.ReLU(),
			nn.Dropout(dropout),
			nn.Linear(hidden_size // 2, 1)
		)

	def forward(self, x, burden_data, seq_lens):
		# --- 1. GATEKEEPER PASS (Full Features) ---
		emb_gk = self.embedding_gk(x)
		packed_gk = nn.utils.rnn.pack_padded_sequence(
			emb_gk, seq_lens.cpu(), batch_first=True, enforce_sorted=False)
		_, (hn_gk, _) = self.rnn_gk(packed_gk)
		context_gk = hn_gk[-1]

		gk_input  = torch.cat([context_gk, burden_data], dim=1)
		gk_logits = self.gatekeeper_head(gk_input)

		# --- 2. SPECIALIST PASS (Masked Features) ---
		x_masked = x * self.icd_mask
		emb_spec = self.embedding_spec(x_masked)
		packed_spec = nn.utils.rnn.pack_padded_sequence(
			emb_spec, seq_lens.cpu(), batch_first=True, enforce_sorted=False)
		_, (hn_spec, _) = self.rnn_spec(packed_spec)
		context_spec = hn_spec[-1]

		spec_input  = torch.cat([context_spec, burden_data], dim=1)
		spec_output = F.relu(self.specialist_head(spec_input))

		return gk_logits, spec_output


def train_joint_model(model, train_loader, val_loader, device='cuda',
					  epochs=100, threshold=10.0, alpha=1.6, deterministic=False,
					  abstain_ceiling=0.10):
	optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

	# AMP is the largest source of run-to-run numerical jitter near decision
	# boundaries (FP16 matmuls are not bit-reproducible across runs). Disable
	# it in deterministic mode and run pure FP32 instead.
	use_amp = (device == 'cuda') and (not deterministic)
	scaler = GradScaler('cuda', enabled=use_amp)
	if deterministic:
		print("[deterministic mode] AMP disabled; running pure FP32")

	# --- FIXED EXPECTED COST HYPERPARAMETERS ---
	fixed_alpha    = alpha   # The exact MAE threshold in days where abstaining is preferred
	warmup_epochs  = 10    
	
	model.to(device)
	best_val_loss = float('inf')
	patience  = 80
	counter   = 0

	for epoch in range(epochs):
		model.train()
		total_loss = 0
		epoch_long_stays    = 0
		epoch_total_samples = 0
		rigor_factor = 1.0

		for batch in train_loader:
			if batch is None: continue
			data, targets, adj_burden, _, seq_lens, _, total_los, current_days = batch

			is_rigorous = (current_days <= threshold)
			is_easy     = (current_days > threshold)
			keep_easy   = (torch.rand(len(current_days)) > rigor_factor).to(device)
			combined_mask = is_rigorous.to(device) | (is_easy.to(device) & keep_easy)

			if not combined_mask.any(): continue

			data       = data.to(device)
			total_los  = total_los.to(device)
			adj_burden = adj_burden.to(device, non_blocking=True)

			final_cls_targets = (total_los.squeeze(-1) > threshold).float()[combined_mask]
			epoch_long_stays     += (final_cls_targets == 1).sum().item()
			epoch_total_samples  += len(final_cls_targets)

			optimizer.zero_grad(set_to_none=True)

			with autocast('cuda', enabled=use_amp):
				gk_logits, spec_preds = model(data, adj_burden, seq_lens)

				gk_logits        = gk_logits[combined_mask]
				spec_preds       = spec_preds[combined_mask]
				
				# Use total_los directly for the regression target
				total_los_filtered = total_los.squeeze(-1)[combined_mask]

				if epoch < warmup_epochs:
					# Force basic classification routing first
					loss_cls = F.cross_entropy(gk_logits[:, :2], final_cls_targets.long(), label_smoothing=0.1)
					# Train specialist to predict Total LOS
					loss_reg = torch.abs(spec_preds.squeeze(-1) - torch.clamp(total_los_filtered, max=threshold)).mean()
					loss = loss_cls + loss_reg
				else:
					# Switch to Expected Cost Routing directly using the fixed clinical threshold
					expected_loss, baseline_mae = expected_routing_loss(
						gk_logits, spec_preds.squeeze(-1), total_los_filtered, threshold, fixed_alpha
					)
					# Add 0.2 * baseline_mae to ensure the specialist keeps learning
					loss = expected_loss + (0.2 * baseline_mae)

			scaler.scale(loss).backward()
			scaler.unscale_(optimizer)
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
			scaler.step(optimizer)
			scaler.update()

			total_loss += loss.item()

		long_ratio = (epoch_long_stays / epoch_total_samples * 100 if epoch_total_samples > 0 else 0)
		print(f"Epoch {epoch+1} | Long Stay Ratio: {long_ratio:.2f}% ({epoch_long_stays}/{epoch_total_samples})")

		if val_loader:
			current_pipeline_mae, current_abstain_rate = validate(
				model, val_loader, device, threshold, fixed_alpha, warmup_epochs, epoch,
				use_amp=use_amp)
			
			if epoch >= warmup_epochs:
				# Hard abstention ceiling: epochs above this rate are ineligible
				# to be saved, regardless of how good their MAE is. Below the
				# ceiling, selection is pure MAE so alpha remains the knob that
				# controls operating-point abstention.
				eligible = (current_abstain_rate <= abstain_ceiling)

				if eligible and current_pipeline_mae < best_val_loss:
					best_val_loss = current_pipeline_mae
					torch.save(model.state_dict(), f"best_joint_model_alpha-{alpha}.pth")
					print(f"--> Saved Best Model (MAE={current_pipeline_mae:.4f}, abstain={current_abstain_rate*100:.1f}%)")
					counter = 0
				else:
					if not eligible:
						print(f"    Skipped save: abstain={current_abstain_rate*100:.1f}% > {abstain_ceiling*100:.0f}% ceiling (MAE={current_pipeline_mae:.4f})")
					counter += 1
					if counter >= patience:
						print("Early stopping triggered.")
						break

		gc.collect()
		torch.cuda.empty_cache()

	model.load_state_dict(torch.load(f"best_joint_model_alpha-{alpha}.pth", map_location=device, weights_only=True))
	torch.save(model.state_dict(), f"final_joint_model_alpha-{alpha}.pth")
	return model


def validate(model, val_loader, device, threshold, fixed_alpha, warmup_epochs, current_epoch, use_amp=True):
	model.eval()
	total_samples   = 0
	pipeline_errors = []
	all_preds       = []

	with torch.no_grad():
		for batch in val_loader:
			if batch is None: continue
			data, targets, adj_burden, _, seq_lens, _, total_los, current_days = batch

			rigorous_mask = (current_days <= threshold).to(device)
			if not rigorous_mask.any(): continue

			data       = data.to(device)
			total_los  = total_los.to(device)
			adj_burden = adj_burden.to(device, non_blocking=True)

			with autocast('cuda', enabled=use_amp):
				gk_logits, spec_preds = model(data, adj_burden, seq_lens)

			gk_logits           = gk_logits[rigorous_mask]
			spec_preds          = spec_preds[rigorous_mask]

			probs = F.softmax(gk_logits, dim=1)
			preds = torch.argmax(probs, dim=1).cpu()

			spec_out = spec_preds.reshape(-1).cpu()
			
			# Evaluate directly against Total LOS
			true_los = total_los.squeeze(-1)[rigorous_mask].cpu()

			# 1. Determine the effective prediction based on routing
			effective_preds = torch.where(preds == 1, torch.full_like(spec_out, threshold), spec_out)
			
			# 2. Clip the true values
			clipped_true = torch.clamp(true_los, max=threshold)
			
			# 3. Calculate absolute errors
			errors = torch.abs(effective_preds - clipped_true)
			
			# 4. Mask out abstentions (class 2) completely
			clean_mask = (preds != 2)
			clean_errors = errors[clean_mask]
			
			if len(clean_errors) > 0:
				pipeline_errors.append(clean_errors)
				
			all_preds.append(preds)
			total_samples += len(preds)

	if pipeline_errors:
		all_errors = torch.cat(pipeline_errors)
		avg_pipeline_mae = all_errors.mean().item()
	else:
		avg_pipeline_mae = float('inf')
		
	all_preds_cat    = torch.cat(all_preds) if all_preds else torch.tensor([])
	actual_abstain_rate = (all_preds_cat.numpy() == 2).mean() if len(all_preds_cat) > 0 else 0.0
	print(f"VAL | Pipeline MAE: {avg_pipeline_mae:.4f} | Abstain: {actual_abstain_rate*100:.2f}%")
	return avg_pipeline_mae, actual_abstain_rate


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("-p", "--pipeline", type=str, required=True,
						help="Path to streaming pipeline directory (or legacy pickle)")
	parser.add_argument("--epochs",     type=int,   default=100)
	parser.add_argument("--batch_size", type=int,   default=32)
	parser.add_argument("--threshold",  type=float, default=10.0)
	parser.add_argument("--num_workers", type=int,  default=3,
						help="DataLoader worker processes (0 = main process only)")
	parser.add_argument("--alpha", type=float, default=1.6)
	parser.add_argument("--abstain_ceiling", type=float, default=0.08,
						help="Maximum abstention rate (0-1) for an epoch to be "
						     "eligible for checkpoint saving. Epochs above this "
						     "ceiling are skipped regardless of MAE.")
	parser.add_argument("--seed",  type=int,   default=12,
						help="Global random seed for reproducibility")
	parser.add_argument("--deterministic", action="store_true",
						help="Strict reproducibility mode: disables AMP, forces "
						     "num_workers=0, and uses deterministic CUDA algorithms. "
						     "Use this for alpha sweeps where run-to-run noise must be minimized.")
	args = parser.parse_args()

	seed_everything(args.seed)

	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	print(f"Using device: {device}")

	if os.path.isdir(args.pipeline):
		print(f"Loading streaming pipeline from directory: {args.pipeline}")
		pipeline = load_streaming_pipeline(args.pipeline)
	else:
		print(f"Loading legacy pipeline pickle: {args.pipeline}")
		with open(args.pipeline, 'rb') as f:
			pipeline = pickle.load(f)

	burden_cache = pipeline.get('burden_cache', {})
	burden_cache = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in burden_cache.items()}

	input_size   = pipeline.get('input_size', 1730)
	train_ds     = pipeline.get('train_dataset')
	val_ds       = pipeline.get('val_dataset')
	test_ds      = pipeline.get('test_dataset')

	collate_with_burden = partial(robust_collate_fn, burden_cache=burden_cache)

	# In strict-reproducibility mode, force num_workers=0. Multi-worker DataLoaders
	# can return batches in nondeterministic order even with a seeded generator,
	# and that order-noise alone can flip argmax decisions near loss boundaries.
	effective_num_workers = 0 if args.deterministic else args.num_workers
	if args.deterministic and args.num_workers != 0:
		print(f"[deterministic mode] Overriding num_workers={args.num_workers} -> 0")

	loader_kwargs = dict(
		batch_size=args.batch_size,
		collate_fn=collate_with_burden,
		num_workers=effective_num_workers,
		pin_memory=(device == 'cuda'),
		persistent_workers=(effective_num_workers > 0),
		worker_init_fn=worker_init_fn,
		generator=torch.Generator().manual_seed(args.seed),
	)

	train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
	val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
	test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

	model = JointPatientRNN(input_size=input_size, hidden_size=256)

	print(f"\nStarting training for {args.epochs} epochs...")
	print(f"Warmup (Abstention-free) period: {int(args.epochs/10)} epochs")

	trained_model = train_joint_model(
		model, train_loader, val_loader,
		device=device, epochs=args.epochs, threshold=args.threshold, alpha=args.alpha,
		deterministic=args.deterministic, abstain_ceiling=args.abstain_ceiling
	)

	print("\n" + "=" * 65)
	print("      DAC FINAL EVALUATION: DUAL-MODE PERFORMANCE")
	print("=" * 65)

	trained_model.eval()
	use_amp_eval = (device == 'cuda') and (not args.deterministic)
	pipeline_results = {
		'combined_mae': [], 'is_abstained': [], 'true_cls': [],
		'preds_cls': [], 'probs': [], 'current_day': [], 'true_los': [], 'spec_out': []
	}

	with torch.no_grad():
		for batch in test_loader:
			if batch is None: continue
			data, targets, adj_burden, _, seq_lens, _, total_los, current_day_in_stay = batch
			data       = data.to(device)
			adj_burden = adj_burden.to(device, non_blocking=True)

			with autocast('cuda', enabled=use_amp_eval):
				gk_logits, spec_preds = trained_model(data, adj_burden, seq_lens)

			probs_batch       = F.softmax(gk_logits, dim=1)
			preds_cls_batch   = torch.argmax(gk_logits, dim=1).cpu().numpy()
			spec_out_batch    = spec_preds.squeeze(-1).cpu().numpy()
			
			# Evaluate against Total LOS
			true_los_batch    = total_los.squeeze(-1).cpu().numpy()
			true_cls_batch    = (total_los.squeeze(-1) > args.threshold).long().numpy()

			for i in range(len(preds_cls_batch)):
				if current_day_in_stay[i].item() > args.threshold: continue

				pipeline_results['probs'].append(probs_batch[i].cpu().numpy())
				pipeline_results['preds_cls'].append(preds_cls_batch[i])
				pipeline_results['true_cls'].append(true_cls_batch[i])
				pipeline_results['current_day'].append(current_day_in_stay[i].item())
				pipeline_results['true_los'].append(true_los_batch[i])
				pipeline_results['spec_out'].append(spec_out_batch[i])
				pipeline_results['is_abstained'].append(preds_cls_batch[i] == 2)

	true_cls     = np.array(pipeline_results['true_cls'])
	is_abstained = np.array(pipeline_results['is_abstained'])
	preds_cls    = np.array(pipeline_results['preds_cls']) # Added explicitly for easier masking
	probs_all    = np.stack(pipeline_results['probs'])
	spec_out     = np.array(pipeline_results['spec_out'])
	true_los     = np.array(pipeline_results['true_los'])
	current_days = np.array(pipeline_results['current_day'])

	clean_mask = ~is_abstained
	print(f"\n[DAC MODE] Coverage: {np.mean(clean_mask)*100:.2f}% ({np.sum(clean_mask)}/{len(clean_mask)})")

	if np.sum(clean_mask) > 0 and len(np.unique(true_cls[clean_mask])) > 1:
		y_true_dac = true_cls[clean_mask]
		y_prob_dac = probs_all[clean_mask, 1] 
		y_pred_dac = preds_cls[clean_mask]

		auc_dac = roc_auc_score(y_true_dac, y_prob_dac)
		auprc_dac = average_precision_score(y_true_dac, y_prob_dac)
		precision_dac = precision_score(y_true_dac, y_pred_dac, zero_division=0)
		recall_dac = recall_score(y_true_dac, y_pred_dac, zero_division=0)
		f1_dac = f1_score(y_true_dac, y_pred_dac, zero_division=0)

		mae_dac = []
		for i in range(len(clean_mask)):
			if clean_mask[i]:
				pred_val = args.threshold if pipeline_results['preds_cls'][i] == 1 else spec_out[i]
				true_val_clipped = min(true_los[i], args.threshold)
				mae_dac.append(abs(pred_val - true_val_clipped))
				
		print(f"[DAC MODE] Pipeline MAE: {np.mean(mae_dac):.4f}")
		print(f"[DAC MODE] Classification | AUC-ROC: {auc_dac:.4f} | AUPRC: {auprc_dac:.4f} | Precision: {precision_dac:.4f} | Recall: {recall_dac:.4f} | F1: {f1_dac:.4f}")
	else:
		print("[DAC MODE] Insufficient clean samples for stats.")

	# --- MODE 2: FORCED PERFORMANCE (No Abstention) ---
	forced_preds = np.argmax(probs_all[:, :2], axis=1)
	
	# Re-normalize probabilities so Short + Long = 1.0 (Ignoring abstain probability mass for exact AUC)
	forced_probs_long = probs_all[:, 1] / (probs_all[:, 0] + probs_all[:, 1] + 1e-7)
	
	auc_forced   = roc_auc_score(true_cls, forced_probs_long)
	auprc_forced = average_precision_score(true_cls, forced_probs_long)
	precision_forced = precision_score(true_cls, forced_preds, zero_division=0)
	recall_forced = recall_score(true_cls, forced_preds, zero_division=0)
	f1_forced = f1_score(true_cls, forced_preds, zero_division=0)

	mae_forced = []
	for i in range(len(true_cls)):
		pred_val = args.threshold if forced_preds[i] == 1 else spec_out[i]
		true_val_clipped = min(true_los[i], args.threshold)
		mae_forced.append(abs(pred_val - true_val_clipped))

	print(f"\n[FORCED MODE] Pipeline MAE: {np.mean(mae_forced):.4f}")
	print(f"[FORCED MODE] Classification | AUC-ROC: {auc_forced:.4f} | AUPRC: {auprc_forced:.4f} | Precision: {precision_forced:.4f} | Recall: {recall_forced:.4f} | F1: {f1_forced:.4f}")

	print("\n" + "-" * 60 + "\nPerformance by Day of Stay\n" + "-" * 60)
	print(f"{'Day':<6} | {'Coverage':<10} | {'DAC MAE':<10} | {'Forced MAE':<10} | {'Samples':<8}")
	print("-" * 60)

	for d in range(1, int(args.threshold) + 1):
		day_mask = (current_days == d)
		if np.any(day_mask):
			day_cov = np.mean(clean_mask[day_mask]) * 100

			day_mae_dac  = []
			day_clean_mask = clean_mask & day_mask
			if np.any(day_clean_mask):
				indices = np.where(day_clean_mask)[0]
				for i in indices:
					pred_val = args.threshold if pipeline_results['preds_cls'][i] == 1 else spec_out[i]
					true_val_clipped = min(true_los[i], args.threshold)
					day_mae_dac.append(abs(pred_val - true_val_clipped))
				avg_mae_dac = np.mean(day_mae_dac)
			else:
				avg_mae_dac = float('nan')

			day_mae_forced = []
			day_indices = np.where(day_mask)[0]
			for i in day_indices:
				pred_val = args.threshold if forced_preds[i] == 1 else spec_out[i]
				true_val_clipped = min(true_los[i], args.threshold)
				day_mae_forced.append(abs(pred_val - true_val_clipped))
			avg_mae_forced = np.mean(day_mae_forced)

			print(f"{d:<6} | {day_cov:>8.2f}% | {avg_mae_dac:>10.4f} | {avg_mae_forced:>10.4f} | {np.sum(day_mask):<8}")

if __name__ == "__main__":
	mp.set_start_method('forkserver', force=True)
	mp.set_sharing_strategy('file_system')
	main()