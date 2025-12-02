import os
### <<< 修正点: 使用するGPUを指定
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"

import numpy as np
import re
import random
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import ListedColormap
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report
from datetime import datetime
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.nn import GATv2Conv
from torch_geometric.data import Data
from torch_geometric.utils import dropout_edge
from torch.utils.tensorboard import SummaryWriter

### <<< 修正点: 計算に使用するGPUデバイスを明示的に指定
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
# --- 1. 設定管理 (Configuration Management) ---
# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
CONFIG = {
    # --- 共通パス設定 ---
    "LABEL_DIR": "/home/nishioka/GNN/GNN_hole/GNN_19class/Def88_19class_label_except1",
    "COORDS_X_PATH": "/home/nishioka/GNN/GNN_hole/GNN_hole_data/normalized_x_2layer.npy",
    "COORDS_Y_PATH": "/home/nishioka/GNN/GNN_hole/GNN_hole_data/normalized_y_2layer.npy",
    "COORDS_Z_PATH": "/home/nishioka/GNN/GNN_hole/GNN_hole_data/normalized_z_2layer.npy",
    "EDGE_INDEX_PATH": "/home/nishioka/GNN/GNN_hole/GNN_hole_data/hole_edges_2layer_best.npy",
    "BASE_OUTPUT_DIR": "/home/nishioka/GNN/GNN_hole/GNN_noise/strongest_model_results_noise_robustness",
    
    "NOISY_DATASET_BASE_DIR": "/home/nishioka/GNN/GNN_hole/GNN_noise/final_datasets_std_then_noise",
    "NOISE_INTENSITY_LEVELS": [0.3], 

    # --- 学習ハイパーパラメータ ---
    "EPOCHS": 300,
    "BATCH_SIZE": 32,
    "GRAD_ACCUMULATION_STEPS": 8,  # 32 * 8 = 256 の実質的バッチサイズ
    "LEARNING_RATE": 3e-4,
    "WEIGHT_DECAY": 1e-5,
    "SCHEDULER_PATIENCE": 20,
    "EARLY_STOPPING_PATIENCE": 50,

    # --- モデルハイパーパラメータ ---
    "HIDDEN_CHANNELS": 32,
    "ATTENTION_HEADS": 4,
    "DROPOUT": 0.01,
    "EDGE_DROPOUT": 0.01,

    # --- 損失関数ハイパーパラメータ ---
    "LOSS_ALPHA": 0.5,
    "LOSS_GAMMA": 2.0,
    "LOSS_DISTANCE_PENALTY": 0.1,
    
    # --- 可視化設定 ---
    "TENSORBOARD_SAMPLES": 10,
}

rcParams['font.family'] = 'serif'
rcParams['font.size'] = 12
NUM_CLASSES = 19
NUM_CLASSES_PER_HEAD = 10
NUM_COLS, NUM_ROWS, VERTICES_PER_LAYER = 57, 125, 6971
TOTAL_ELEMENTS = NUM_COLS * NUM_ROWS
hole_elements = [r * NUM_COLS + c - 1 for r in list(range(51, 58)) + list(range(77, 92))
                 for c in range(26, 33)]

# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
# --- 2. データ変換ヘルパー関数 ---
# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
def process_data_for_plotting(data_1d):
    layer1_data = data_1d[:VERTICES_PER_LAYER]; layer2_data = data_1d[VERTICES_PER_LAYER:] if len(data_1d) > VERTICES_PER_LAYER else []
    layer1_full, layer2_full = np.full(TOTAL_ELEMENTS, np.nan), np.full(TOTAL_ELEMENTS, np.nan)
    data_idx = 0
    for i in range(TOTAL_ELEMENTS):
        if i not in hole_elements:
            if data_idx < len(layer1_data): layer1_full[i] = layer1_data[data_idx]
            if data_idx < len(layer2_data): layer2_full[i] = layer2_data[data_idx]
            data_idx += 1
    return np.flipud(np.rot90(layer1_full.reshape((NUM_ROWS, NUM_COLS)), k=1)), np.flipud(np.rot90(layer2_full.reshape((NUM_ROWS, NUM_COLS)), k=1))

def remove_spines_and_ticks(ax):
    for side in ["top", "right", "left", "bottom"]: ax.spines[side].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
# --- 3. カスタムPyTorch Geometricデータセット ---
# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
class CFRPGraphDataset(Dataset):
    def __init__(self, data_dir, label_dir, config=CONFIG):
        self.data_dir, self.label_dir, self.config = data_dir, label_dir, config
        all_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]; self.file_list = []
        print(f"Checking for corresponding labels in '{label_dir}'...")
        for filename in tqdm(all_files, desc=f"  Filtering {os.path.basename(data_dir)}"):
            label_filename = filename.replace('.npy', '_19label.npy')
            if os.path.exists(os.path.join(self.label_dir, label_filename)): self.file_list.append(filename)
        print(f"  Found {len(self.file_list)} files with corresponding labels.")
        self.coords = np.hstack([np.load(config["COORDS_X_PATH"])[:, np.newaxis], np.load(config["COORDS_Y_PATH"])[:, np.newaxis], np.load(config["COORDS_Z_PATH"])[:, np.newaxis]])
        self.edge_index = torch.tensor(np.load(config["EDGE_INDEX_PATH"]).T, dtype=torch.long)

    def __len__(self): return len(self.file_list)

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        dspss_path, label_filename = os.path.join(self.data_dir, filename), filename.replace('.npy', '_19label.npy')
        label_path = os.path.join(self.label_dir, label_filename)
        dspss_1d, label_one_hot = np.load(dspss_path), np.load(label_path)
        label_1d = np.argmax(label_one_hot, axis=1).astype(np.int64)
        node_features = np.hstack([self.coords, dspss_1d[:, np.newaxis]]).astype(np.float32)
        data = Data(x=torch.from_numpy(node_features), y=torch.from_numpy(label_1d), edge_index=self.edge_index)
        data.filename = filename
        return data

# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
# --- 4. GNNモデル (DualHeadGATv2) ---
# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
class DualHeadGATv2(nn.Module):
    def __init__(self, in_channels=4, hidden_channels=32, num_classes_per_head=10, heads=4, dropout=0.01, edge_dropout=0.01):
        super().__init__()
        self.dropout_rate, self.edge_dropout_rate = dropout, edge_dropout
        self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=heads, concat=True); self.bn1 = nn.BatchNorm1d(hidden_channels * heads); self.proj1 = nn.Linear(in_channels, hidden_channels * heads)
        self.conv2 = GATv2Conv(hidden_channels * heads, hidden_channels * 2, heads=heads, concat=True); self.bn2 = nn.BatchNorm1d(hidden_channels * 2 * heads); self.proj2 = nn.Linear(hidden_channels * heads, hidden_channels * 2 * heads)
        self.conv3 = GATv2Conv(hidden_channels * 2 * heads, hidden_channels * 2, heads=heads, concat=True); self.bn3 = nn.BatchNorm1d(hidden_channels * 2 * heads); self.proj3 = nn.Linear(hidden_channels * 2 * heads, hidden_channels * 2 * heads)
        self.upper_head = nn.Linear(hidden_channels * 2 * heads, num_classes_per_head)
        self.lower_head = nn.Linear(hidden_channels * 2 * heads, num_classes_per_head)
        self.dropout = nn.Dropout(p=self.dropout_rate)

    def forward(self, x, edge_index, batch, ptr):
        if self.training: edge_index, _ = dropout_edge(edge_index, p=self.edge_dropout_rate, training=self.training)
        x_res, x_conv = self.proj1(x), self.conv1(x, edge_index); x = F.leaky_relu(self.bn1(x_conv + x_res)); x = self.dropout(x)
        x_res, x_conv = self.proj2(x), self.conv2(x, edge_index); x = F.leaky_relu(self.bn2(x_conv + x_res)); x = self.dropout(x)
        x_res, x_conv = self.proj3(x), self.conv3(x, edge_index); x = F.leaky_relu(self.bn3(x_conv + x_res)); x = self.dropout(x)
        node_indices_within_graph = torch.arange(x.size(0), device=x.device) - ptr[batch]
        batch_mask_lower = node_indices_within_graph < VERTICES_PER_LAYER
        return self.upper_head(x[~batch_mask_lower]), self.lower_head(x[batch_mask_lower])

# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
# --- 5. カスタム損失関数 ---
# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
class OrdinalFocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, distance_penalty=0.1, weight=None):
        super().__init__()
        self.alpha, self.gamma, self.distance_penalty = alpha, gamma, distance_penalty
        self.weight = weight
        self.cross_entropy = nn.CrossEntropyLoss(weight=self.weight, reduction='none')

    def forward(self, logits, targets):
        ce_loss = self.cross_entropy(logits, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss
        preds = torch.argmax(logits, dim=1)
        distance = torch.abs(preds - targets).float()
        is_defect = (targets != 0)
        penalty = self.distance_penalty * distance[is_defect]
        final_loss = focal_loss.clone()
        final_loss[is_defect] = final_loss[is_defect] * (1 + penalty)
        return final_loss.mean()

# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
# --- 6. 学習・評価・可視化のヘルパー関数 ---
# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
def compute_class_weights(dataset, num_classes):
    print("\n--- Calculating Class Weights ---")
    num_nodes_per_class = torch.zeros(num_classes, dtype=torch.long)
    for data in tqdm(dataset, desc="  Counting class occurrences"):
        labels = data.y
        lower_labels = labels[:VERTICES_PER_LAYER]
        upper_labels_orig = labels[VERTICES_PER_LAYER:]
        upper_labels_remapped = torch.where(upper_labels_orig > 0, upper_labels_orig - (num_classes-1), 0)
        num_nodes_per_class += torch.bincount(lower_labels, minlength=num_classes)
        num_nodes_per_class += torch.bincount(upper_labels_remapped, minlength=num_classes)

    total_nodes = num_nodes_per_class.sum()
    weights = total_nodes / (num_classes * num_nodes_per_class + 1e-6)
    weights[0] = 1.0
    print("  Calculated Class Weights:")
    for i, w in enumerate(weights): print(f"    Class {i}: {w:.4f}")
    return weights

def train_one_epoch(model, loader, optimizer, loss_fn, device, writer, epoch, grad_accumulation_steps):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    for i, data in enumerate(tqdm(loader, desc="  Training", leave=False)):
        data = data.to(device)
        
        upper_logits, lower_logits = model(x=data.x, edge_index=data.edge_index, batch=data.batch, ptr=data.ptr)
        
        node_indices_within_graph = torch.arange(data.y.size(0), device=data.y.device) - data.ptr[data.batch]
        batch_mask_lower = node_indices_within_graph < VERTICES_PER_LAYER
        lower_y = data.y[batch_mask_lower]
        upper_y_orig = data.y[~batch_mask_lower]
        upper_y_remapped = torch.where(upper_y_orig > (NUM_CLASSES_PER_HEAD-1), upper_y_orig - (NUM_CLASSES_PER_HEAD-1), 0)
        
        loss_lower, loss_upper = loss_fn(lower_logits, lower_y), loss_fn(upper_logits, upper_y_remapped)
        loss = (loss_lower + loss_upper) / grad_accumulation_steps
        
        loss.backward()
        total_loss += loss.item() * grad_accumulation_steps
        
        if (i + 1) % grad_accumulation_steps == 0 or (i + 1) == len(loader):
            for name, param in model.named_parameters():
                if param.grad is not None: writer.add_histogram(f'Gradients/{name}', param.grad, epoch)
            
            optimizer.step()
            optimizer.zero_grad()

    for name, param in model.named_parameters(): writer.add_histogram(f'Weights/{name}', param, epoch)
    return total_loss / len(loader)

def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data in tqdm(loader, desc="  Evaluating", leave=False):
            data = data.to(device)
            upper_logits, lower_logits = model(x=data.x, edge_index=data.edge_index, batch=data.batch, ptr=data.ptr)
            node_indices_within_graph = torch.arange(data.y.size(0), device=data.y.device) - data.ptr[data.batch]
            batch_mask_lower = node_indices_within_graph < VERTICES_PER_LAYER
            lower_y, upper_y_orig = data.y[batch_mask_lower], data.y[~batch_mask_lower]
            upper_y_remapped = torch.where(upper_y_orig > (NUM_CLASSES_PER_HEAD-1), upper_y_orig - (NUM_CLASSES_PER_HEAD-1), 0)
            loss = loss_fn(lower_logits, lower_y) + loss_fn(upper_logits, upper_y_remapped)
            total_loss += loss.item()
            lower_preds, upper_preds_remapped = lower_logits.argmax(dim=1), upper_logits.argmax(dim=1)
            upper_preds_orig = torch.where(upper_preds_remapped > 0, upper_preds_remapped + (NUM_CLASSES_PER_HEAD-1), 0)
            combined_preds_placeholder = torch.zeros_like(data.y)
            combined_preds_placeholder[batch_mask_lower] = lower_preds
            combined_preds_placeholder[~batch_mask_lower] = upper_preds_orig
            all_preds.append(combined_preds_placeholder.cpu().numpy()); all_labels.append(data.y.cpu().numpy())
    all_preds, all_labels = np.concatenate(all_preds), np.concatenate(all_labels)
    true_binary, pred_binary = (all_labels != 0).astype(int), (all_preds != 0).astype(int)
    metrics = {
        "loss": total_loss / len(loader),
        "f1_macro": f1_score(true_binary, pred_binary, zero_division=0, average='macro'),
        "precision_macro": precision_score(true_binary, pred_binary, zero_division=0, average='macro'),
        "recall_macro": recall_score(true_binary, pred_binary, zero_division=0, average='macro')
    }
    return metrics, all_labels, all_preds

def plot_history(df_history, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10)); fig.suptitle('Training History', fontsize=16)
    axes[0, 0].plot(df_history['epoch'], df_history['train_loss'], label='Train Loss'); axes[0, 0].plot(df_history['epoch'], df_history['loss'], label='Validation Loss'); axes[0, 0].set(xlabel='Epoch', ylabel='Loss'); axes[0, 0].legend(); axes[0, 0].grid(True)
    axes[0, 1].plot(df_history['epoch'], df_history['f1_macro'], label='Validation F1'); axes[0, 1].set(xlabel='Epoch', ylabel='F1 Score'); axes[0, 1].legend(); axes[0, 1].grid(True)
    axes[1, 0].plot(df_history['epoch'], df_history['precision_macro'], label='Validation Precision'); axes[1, 0].set(xlabel='Epoch', ylabel='Precision'); axes[1, 0].legend(); axes[1, 0].grid(True)
    axes[1, 1].plot(df_history['epoch'], df_history['recall_macro'], label='Validation Recall'); axes[1, 1].set(xlabel='Epoch', ylabel='Recall'); axes[1, 1].legend(); axes[1, 1].grid(True)
    plt.tight_layout(rect=[0, 0, 1, 0.96]); plt.savefig(save_path); plt.close()

def plot_confusion_matrix(labels, preds, save_path):
    cm = confusion_matrix(labels, preds); class_names = ['intact'] + [f'L{i}' for i in range(2, NUM_CLASSES + 1)]
    plt.figure(figsize=(12, 10)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names);
    plt.title('Confusion Matrix'); plt.ylabel('True Label'); plt.xlabel('Predicted Label'); plt.tight_layout(); plt.savefig(save_path); plt.close()

def log_predictions_to_tensorboard(model, loader, writer, device, num_samples):
    model.eval()
    data_iterator = iter(loader)
    base_cmap = plt.colormaps.get_cmap("coolwarm"); defect_cmap = ListedColormap(base_cmap(np.linspace(0, 1, NUM_CLASSES))); dpsss_cmap = 'jet'
    with torch.no_grad():
        for i in range(num_samples):
            try:
                data = next(data_iterator); data = data.to(device)
                upper_logits, lower_logits = model(x=data.x, edge_index=data.edge_index, batch=data.batch, ptr=data.ptr)
                lower_preds = lower_logits.argmax(dim=1)
                upper_preds_remapped = upper_logits.argmax(dim=1)
                upper_preds_orig = torch.where(upper_preds_remapped > 0, upper_preds_remapped + (NUM_CLASSES_PER_HEAD-1), 0)
                preds = torch.cat([lower_preds, upper_preds_orig], dim=0).cpu().numpy()
                labels = data.y.cpu().numpy(); dspss = data.x[:, -1].cpu().numpy(); filename = data.filename[0]
                dspss_map_bottom, dspss_map_upper = process_data_for_plotting(dspss)
                label_map_bottom, label_map_upper = process_data_for_plotting(labels)
                pred_map_bottom, pred_map_upper = process_data_for_plotting(preds)
                fig, axes = plt.subplots(2, 3, figsize=(18, 10)); fig.suptitle(f"Prediction for: {filename}", fontsize=16)
                axes[0, 0].imshow(dspss_map_upper, cmap=dpsss_cmap, aspect="equal", interpolation='none'); axes[0, 0].set_title("Input DSPSS (Upper)")
                axes[0, 1].imshow(np.ma.masked_where(np.isnan(label_map_upper), label_map_upper), cmap=defect_cmap, aspect="equal", interpolation='none', vmin=0, vmax=NUM_CLASSES-1); axes[0, 1].set_title("Ground Truth (Upper)")
                axes[0, 2].imshow(np.ma.masked_where(np.isnan(pred_map_upper), pred_map_upper), cmap=defect_cmap, aspect="equal", interpolation='none', vmin=0, vmax=NUM_CLASSES-1); axes[0, 2].set_title("Prediction (Upper)")
                axes[1, 0].imshow(dspss_map_bottom, cmap=dpsss_cmap, aspect="equal", interpolation='none'); axes[1, 0].set_title("Input DSPSS (Bottom)")
                axes[1, 1].imshow(np.ma.masked_where(np.isnan(label_map_bottom), label_map_bottom), cmap=defect_cmap, aspect="equal", interpolation='none', vmin=0, vmax=NUM_CLASSES-1); axes[1, 1].set_title("Ground Truth (Bottom)")
                axes[1, 2].imshow(np.ma.masked_where(np.isnan(pred_map_bottom), pred_map_bottom), cmap=defect_cmap, aspect="equal", interpolation='none', vmin=0, vmax=NUM_CLASSES-1); axes[1, 2].set_title("Prediction (Bottom)")
                for ax in axes.flatten(): remove_spines_and_ticks(ax)
                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                writer.add_figure(f'Predictions/sample_{i}', fig, global_step=0)
            except StopIteration: break
    print(f"  🖼️  {num_samples} prediction samples logged to TensorBoard.")

# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
# --- 7. メイン実行ブロック ---
# =_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=_=
if __name__ == "__main__":
    
    print(f"Using device: {DEVICE}")
    
    tensorboard_parent_dir = os.path.join(CONFIG["BASE_OUTPUT_DIR"], 'tensorboard')
    os.makedirs(tensorboard_parent_dir, exist_ok=True)
    
    for noise_level in CONFIG["NOISE_INTENSITY_LEVELS"]:
        print(f"\n\n{'='*80}")
        print(f"--- STARTING EXPERIMENT FOR NOISE LEVEL: {noise_level} ---")
        print(f"{'='*80}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"noise_{noise_level}_{timestamp}"
        
        run_output_dir = os.path.join(CONFIG["BASE_OUTPUT_DIR"], run_name)
        os.makedirs(run_output_dir, exist_ok=True)
        print(f"--- Artifacts will be saved to: {run_output_dir} ---")
        
        tensorboard_log_dir = os.path.join(tensorboard_parent_dir, run_name)
        writer = SummaryWriter(log_dir=tensorboard_log_dir)
        print(f"--- TensorBoard logs will be saved to: {tensorboard_log_dir} ---")

        train_dir = os.path.join(CONFIG["NOISY_DATASET_BASE_DIR"], f"train_std_noise_{noise_level}")
        val_dir = os.path.join(CONFIG["NOISY_DATASET_BASE_DIR"], f"validation_std_noise_{noise_level}")
        test_dir = os.path.join(CONFIG["NOISY_DATASET_BASE_DIR"], f"test_std_noise_{noise_level}")
        
        print("\n--- Loading Datasets ---")
        train_dataset = CFRPGraphDataset(train_dir, CONFIG["LABEL_DIR"])
        val_dataset = CFRPGraphDataset(val_dir, CONFIG["LABEL_DIR"])
        test_dataset = CFRPGraphDataset(test_dir, CONFIG["LABEL_DIR"])
        
        train_loader = DataLoader(train_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        print(f"Train/Val/Test split for noise {noise_level}: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")

        class_weights = compute_class_weights(train_dataset, num_classes=NUM_CLASSES_PER_HEAD).to(DEVICE)

        print("\n--- Initializing Model ---")
        model = DualHeadGATv2(hidden_channels=CONFIG["HIDDEN_CHANNELS"], heads=CONFIG["ATTENTION_HEADS"], dropout=CONFIG["DROPOUT"], edge_dropout=CONFIG["EDGE_DROPOUT"], num_classes_per_head=NUM_CLASSES_PER_HEAD).to(DEVICE)
        
        print("Model Parameters:")
        total_params = 0
        for name, param in model.named_parameters():
            if param.requires_grad:
                num_params = param.numel()
                total_params += num_params
                print(f"{name:40} | shape: {str(list(param.shape)):<20} | params: {num_params}")
        print(f"{'-'*70}")
        print(f"Total trainable parameters: {total_params}")
        print(f"{'-'*70}")

        loss_fn = OrdinalFocalLoss(alpha=CONFIG["LOSS_ALPHA"], gamma=CONFIG["LOSS_GAMMA"], distance_penalty=CONFIG["LOSS_DISTANCE_PENALTY"], weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["LEARNING_RATE"], weight_decay=CONFIG["WEIGHT_DECAY"])
        scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=CONFIG["SCHEDULER_PATIENCE"])
        
        sample_data = next(iter(train_loader)).to(DEVICE)
        writer.add_graph(model, (sample_data.x, sample_data.edge_index, sample_data.batch, sample_data.ptr))
        
        print("\n--- Starting Training ---")
        best_val_loss = float('inf'); early_stopping_counter = 0; history = []
        for epoch in range(1, CONFIG["EPOCHS"] + 1):
            print(f"\nEpoch {epoch}/{CONFIG['EPOCHS']} for Noise Level {noise_level}")
            train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, DEVICE, writer, epoch, CONFIG["GRAD_ACCUMULATION_STEPS"])
            val_metrics, _, _ = evaluate(model, val_loader, loss_fn, DEVICE)
            scheduler.step(val_metrics['loss'])
            print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | Val F1: {val_metrics['f1_macro']:.4f}")
            history.append({**{'epoch': epoch, 'train_loss': train_loss}, **val_metrics})
            writer.add_scalar('Loss/train', train_loss, epoch); writer.add_scalar('Loss/validation', val_metrics['loss'], epoch)
            writer.add_scalar('F1_Macro/validation', val_metrics['f1_macro'], epoch)
            writer.add_scalar('Precision_Macro/validation', val_metrics['precision_macro'], epoch)
            writer.add_scalar('Recall_Macro/validation', val_metrics['recall_macro'], epoch)
            writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                torch.save(model.state_dict(), os.path.join(run_output_dir, 'best_model.pth'))
                print(f"  ✨ Best model saved with validation loss: {best_val_loss:.4f}")
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1
                print(f"  ⚠️ No improvement in validation loss for {early_stopping_counter} epochs.")
            if early_stopping_counter >= CONFIG["EARLY_STOPPING_PATIENCE"]:
                print(f"\n--- 🛑 Early stopping triggered after {epoch} epochs. ---")
                break
                
        print(f"\n--- Final Evaluation on Test Set for Noise Level {noise_level} ---")
        model.load_state_dict(torch.load(os.path.join(run_output_dir, 'best_model.pth')))
        test_metrics, test_labels, test_preds = evaluate(model, test_loader, loss_fn, DEVICE)
        print("\n--- Test Results ---")
        for k, v in test_metrics.items(): print(f"  Test {k.capitalize()}: {v:.4f}")
        
        df_history = pd.DataFrame(history)
        df_history.to_csv(os.path.join(run_output_dir, 'training_history.csv'), index=False)
        
        ### <<< 修正点: ファイル名にF1スコアを含める
        f1_score_val = test_metrics['f1_macro']
        results_filename = f"test_results_f1_{f1_score_val:.4f}.txt"
        with open(os.path.join(run_output_dir, results_filename), 'w') as f:
            for k, v in test_metrics.items(): f.write(f"{k}: {v}\n")
            report = classification_report(test_labels, test_preds, target_names=['intact'] + [f'L{i}' for i in range(2, NUM_CLASSES + 1)], zero_division=0)
            f.write("\n\n--- Classification Report ---\n"); f.write(report)
        
        plot_history(df_history, os.path.join(run_output_dir, 'training_history.png'))
        plot_confusion_matrix(test_labels, test_preds, os.path.join(run_output_dir, 'confusion_matrix.png'))
        
        log_predictions_to_tensorboard(model, test_loader, writer, DEVICE, num_samples=CONFIG["TENSORBOARD_SAMPLES"])
        
        hparams = {k: v for k, v in CONFIG.items() if isinstance(v, (int, float, str, bool))}
        hparams['noise_level'] = noise_level
        final_metrics = {f'hparam/test_{k}': v for k, v in test_metrics.items()}
        writer.add_hparams(hparams, final_metrics)
        
        report_dict = classification_report(test_labels, test_preds, target_names=['intact'] + [f'L{i}' for i in range(2, NUM_CLASSES + 1)], zero_division=0, output_dict=True)
        for class_name, metrics in report_dict.items():
            if isinstance(metrics, dict):
                for metric_name, value in metrics.items(): writer.add_scalar(f'PerClass_Metrics/{class_name}/{metric_name}', value, 0)
        
        writer.close()
        print(f"\n✅ Experiment for Noise Level {noise_level} finished. Artifacts saved to '{run_output_dir}'")

    print(f"\n\n🎉🎉🎉 ALL EXPERIMENTS FINISHED! 🎉🎉🎉")
    print(f"To view all results, run: tensorboard --logdir {tensorboard_parent_dir}")




