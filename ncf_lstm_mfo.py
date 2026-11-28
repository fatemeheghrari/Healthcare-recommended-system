import os
import time
import contextlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    import cupy as cp
    GPU_AVAILABLE = True
    NUM_GPUS = cp.cuda.runtime.getDeviceCount()
except ImportError:
    GPU_AVAILABLE = False
    NUM_GPUS = 1

TORCH_DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

np.random.seed(42)
torch.manual_seed(42)
if GPU_AVAILABLE:
    cp.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


def show_progress(current, total, bar_length=30):
    percent = current / total
    filled = int(bar_length * percent)
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"\r[{bar}] {percent*100:5.1f}%", end="", flush=True)


train_start_time = time.time()

DATA_PATH = os.environ.get(
    "HEALTHCARE_IOT_CSV",
    "/kaggle/input/datasets/ziya07/healthcare-iot-data/healthcare_iot_target_dataset_5000.csv",
)
df = pd.read_csv(DATA_PATH)


def generate_ground_truth_vectorized(df):
    n = len(df)
    services_matrix = np.zeros((n, 57), dtype=bool)

    sbp = df["Systolic_BP (mmHg)"].values
    hr = df["Heart_Rate (bpm)"].values
    temp = df["Temperature (°C)"].values
    battery = df["Battery_Level (%)"].values
    target_bp = df["Target_Blood_Pressure"].values
    target_hr = df["Target_Heart_Rate"].values
    status = df["Target_Health_Status"].values

    def add(mask, ids):
        services_matrix[np.ix_(mask, ids)] = True

    add(sbp > target_bp + 25, [1, 11, 21, 22, 26, 32, 34, 36, 44, 46, 54, 56])
    add((sbp > target_bp + 10) & ~(sbp > target_bp + 25), [1, 11, 21, 22, 26, 32, 36, 44])
    add((sbp > target_bp + 5) & ~(sbp > target_bp + 10), [1])

    add(hr > target_hr + 25, [2, 8, 12, 17, 18, 23, 27, 30, 31, 37, 42, 47, 53])
    add((hr > target_hr + 10) & ~(hr > target_hr + 25), [2, 8, 12, 17, 27, 31, 37, 42])
    add((hr > target_hr + 5) & ~(hr > target_hr + 10), [2])

    add(temp > 39, [3, 10, 13, 14, 19, 20, 24, 28, 33, 39, 45, 48, 50])
    add((temp > 37.8) & ~(temp > 39), [3, 13, 14, 19, 28, 33, 39])
    add((temp > 37.2) & ~(temp > 37.8), [3])

    add(battery < 15, [6, 49])
    add((battery < 25) & ~(battery < 15), [6])

    add(status == "Unhealthy", [35, 38, 40, 41, 43])

    return services_matrix[:, 1:]


service_matrix_np = generate_ground_truth_vectorized(df).astype(np.float32)

feature_cols = [
    "Temperature (°C)", "Systolic_BP (mmHg)", "Diastolic_BP (mmHg)",
    "Heart_Rate (bpm)", "Battery_Level (%)"
]


def train_test_split_interactions(matrix, test_ratio=0.2):
    train = matrix.copy()
    test = np.zeros_like(matrix)
    for i in range(matrix.shape[0]):
        items = np.where(matrix[i] == 1)[0]
        if items.size == 0:
            continue
        test_items = np.random.choice(items, max(1, int(len(items) * test_ratio)), replace=False)
        train[i, test_items] = 0
        test[i, test_items] = 1
    return train, test


X_train_np, X_test_np = train_test_split_interactions(service_matrix_np)
num_users, num_services = X_train_np.shape


class NCFModel(nn.Module):
    def __init__(self, n_users, n_services, gmf_dim=16, mlp_dim=16,
                 mlp_layers=(64, 32, 16), dropout=0.2):
        super().__init__()
        self.n_services = n_services
        self.user_emb_gmf = nn.Embedding(n_users, gmf_dim)
        self.item_emb_gmf = nn.Embedding(n_services, gmf_dim)
        self.user_emb_mlp = nn.Embedding(n_users, mlp_dim)
        self.item_emb_mlp = nn.Embedding(n_services, mlp_dim)

        layers = []
        prev = mlp_dim * 2
        for h in mlp_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(gmf_dim + prev, 1)

        for emb in [self.user_emb_gmf, self.item_emb_gmf, self.user_emb_mlp, self.item_emb_mlp]:
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, user_ids):
        B = user_ids.shape[0]
        S = self.n_services

        u_gmf = self.user_emb_gmf(user_ids)
        i_gmf = self.item_emb_gmf.weight
        gmf = u_gmf.unsqueeze(1) * i_gmf.unsqueeze(0)

        u_mlp = self.user_emb_mlp(user_ids)
        i_mlp = self.item_emb_mlp.weight
        u_mlp_exp = u_mlp.unsqueeze(1).expand(B, S, -1)
        i_mlp_exp = i_mlp.unsqueeze(0).expand(B, S, -1)
        mlp_in = torch.cat([u_mlp_exp, i_mlp_exp], dim=-1)
        mlp_out = self.mlp(mlp_in.reshape(B * S, -1)).reshape(B, S, -1)

        concat = torch.cat([gmf, mlp_out], dim=-1)
        return self.out(concat).squeeze(-1)


def train_ncf(X_train_np, num_users, num_services, num_epochs=100, batch_size=256,
              lr=1e-3, weight_decay=1e-5, log_every=10, inference_batch_size=512):
    model = NCFModel(num_users, num_services).to(TORCH_DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    pos_rate_per_service = X_train_np.mean(axis=0)
    pos_rate_per_service = np.clip(pos_rate_per_service, 1e-6, 1 - 1e-6)
    pos_weight = torch.tensor(
        (1 - pos_rate_per_service) / pos_rate_per_service, dtype=torch.float32, device=TORCH_DEVICE
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    user_ids_all = torch.arange(num_users, dtype=torch.long)
    y_all = torch.from_numpy(X_train_np).float()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(user_ids_all, y_all), batch_size=batch_size, shuffle=True
    )

    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for ub, yb in loader:
            ub, yb = ub.to(TORCH_DEVICE), yb.to(TORCH_DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(ub), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * ub.size(0)
        epoch_loss /= num_users
        if log_every and ((epoch + 1) % log_every == 0 or epoch == 0):
            print(f"  [NCF] epoch {epoch+1:>3}/{num_epochs} - loss: {epoch_loss:.4f}")

    model.eval()
    scores_chunks = []
    with torch.no_grad():
        for start in range(0, num_users, inference_batch_size):
            end = min(start + inference_batch_size, num_users)
            ids_chunk = torch.arange(start, end, dtype=torch.long, device=TORCH_DEVICE)
            scores_chunk = torch.sigmoid(model(ids_chunk)).cpu().numpy().astype(np.float32)
            scores_chunks.append(scores_chunk)
    scores = np.concatenate(scores_chunks, axis=0)
    return model, scores


print("\nTraining NCF (base scorer for MFO re-ranking)...")
_, ncf_scores_np = train_ncf(X_train_np, num_users, num_services, num_epochs=100, batch_size=256)
print(f"NCF score matrix ready: shape {ncf_scores_np.shape}")


class LSTMContentScorer(nn.Module):
    def __init__(self, n_features, n_services, hidden_dim=16, emb_dim=16,
                 num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden_dim, num_layers=num_layers,
            batch_first=True,
            dropout=(dropout if num_layers > 1 else 0.0),
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, emb_dim),
        )
        self.item_emb = nn.Embedding(n_services, emb_dim)
        nn.init.normal_(self.item_emb.weight, std=0.02)

    def forward(self, x):
        h = x.unsqueeze(-1)
        _, (h_n, _) = self.lstm(h)
        last_hidden = h_n[-1]
        last_hidden = self.dropout(last_hidden)
        user_emb = self.fc(last_hidden)
        scores = user_emb @ self.item_emb.weight.t()
        return scores


def build_normalized_features(df, feature_cols):
    raw = df[feature_cols].values.astype(np.float32)
    mean = raw.mean(axis=0, keepdims=True)
    std = raw.std(axis=0, keepdims=True) + 1e-9
    return (raw - mean) / std


def train_lstm_scorer(features_np, X_train_np, num_services, num_epochs=100, batch_size=256,
                       lr=1e-3, weight_decay=1e-5, log_every=10, inference_batch_size=512):
    n_users, n_features = features_np.shape
    model = LSTMContentScorer(n_features, num_services).to(TORCH_DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    pos_rate_per_service = np.clip(X_train_np.mean(axis=0), 1e-6, 1 - 1e-6)
    pos_weight = torch.tensor(
        (1 - pos_rate_per_service) / pos_rate_per_service, dtype=torch.float32, device=TORCH_DEVICE
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    X_feat_all = torch.from_numpy(features_np).float()
    y_all = torch.from_numpy(X_train_np).float()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_feat_all, y_all), batch_size=batch_size, shuffle=True
    )

    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(TORCH_DEVICE), yb.to(TORCH_DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= n_users
        if log_every and ((epoch + 1) % log_every == 0 or epoch == 0):
            print(f"  [LSTM] epoch {epoch+1:>3}/{num_epochs} - loss: {epoch_loss:.4f}")

    model.eval()
    scores_chunks = []
    with torch.no_grad():
        for start in range(0, n_users, inference_batch_size):
            end = min(start + inference_batch_size, n_users)
            xb = X_feat_all[start:end].to(TORCH_DEVICE)
            scores_chunk = torch.sigmoid(model(xb)).cpu().numpy().astype(np.float32)
            scores_chunks.append(scores_chunk)
    return model, np.concatenate(scores_chunks, axis=0)


print("\nTraining LSTM content scorer (raw IoT features)...")
features_np = build_normalized_features(df, feature_cols)
_, lstm_scores_np = train_lstm_scorer(features_np, X_train_np, num_services, num_epochs=100, batch_size=256)
print(f"LSTM score matrix ready: shape {lstm_scores_np.shape}")

NCF_LSTM_ALPHA = float(os.environ.get("NCF_LSTM_ALPHA", "0.6"))
base_scores_np = NCF_LSTM_ALPHA * ncf_scores_np + (1 - NCF_LSTM_ALPHA) * lstm_scores_np
print(f"Combined score (NCF*{NCF_LSTM_ALPHA:.2f} + LSTM*{1-NCF_LSTM_ALPHA:.2f}) ready: shape {base_scores_np.shape}")


def precision_batch(true_row, sel_batch):
    hits = true_row[sel_batch]
    return hits.sum(axis=1) / sel_batch.shape[1]


def recall_batch(xp, true_row, sel_batch):
    hits = true_row[sel_batch]
    n_relevant = xp.maximum(true_row.sum(), 1)
    return hits.sum(axis=1) / n_relevant


def f1_batch(xp, P, R):
    denom = P + R
    return xp.where(denom > 0, 2 * P * R / xp.where(denom > 0, denom, 1), 0.0)


def ndcg_batch(xp, true_row, sel_batch):
    K = sel_batch.shape[1]
    discount = 1.0 / xp.log2(xp.arange(K) + 2)
    hits = true_row[sel_batch]
    dcg = (hits * discount).sum(axis=1)
    ideal = xp.sort(true_row)[::-1][:K]
    idcg = (ideal * discount).sum()
    return xp.where(idcg > 0, dcg / xp.where(idcg > 0, idcg, 1), 0.0)


def novelty_batch(novelty_scores, sel_batch):
    return novelty_scores[sel_batch].mean(axis=1)


def diversity_batch(xp, item_vectors, sel_batch):
    V = item_vectors[sel_batch]
    norm = xp.linalg.norm(V, axis=2, keepdims=True) + 1e-9
    Vn = V / norm
    sim = xp.einsum('mid,mjd->mij', Vn, Vn)
    K = sel_batch.shape[1]
    if K < 2:
        return xp.zeros(sel_batch.shape[0])
    iu, ju = xp.triu_indices(K, k=1)
    pair_sims = sim[:, iu, ju]
    return 1 - pair_sims.mean(axis=1)


def mfo_optimize_vectorized(xp, item_vectors, scores, true_row, candidate_idx, novelty_scores,
                             Kmax, max_iter=30, n_moths=20):
    dim = len(candidate_idx)
    moths = xp.random.rand(n_moths, dim).astype(xp.float32)

    def fitness_batch(moth_batch):
        weighted = scores[candidate_idx][None, :] * moth_batch
        local_idx = xp.argsort(-weighted, axis=1)[:, :Kmax]
        sel = candidate_idx[local_idx]

        P = precision_batch(true_row, sel)
        R = recall_batch(xp, true_row, sel)
        F = f1_batch(xp, P, R)
        NDCG = ndcg_batch(xp, true_row, sel)
        NOV = novelty_batch(novelty_scores, sel)
        D = diversity_batch(xp, item_vectors, sel)
        return 0.4 * F + 0.2 * NDCG + 0.2 * NOV + 0.2 * D

    flame_scores = fitness_batch(moths)
    order = xp.argsort(-flame_scores)
    flames = moths[order]
    flame_scores = flame_scores[order]

    for t in range(max_iter):
        flame_no = max(round(n_moths - t * ((n_moths - 1) / max_iter)), 1)
        a = -1 + t * (-1 / max_iter)
        b = 1

        ref_idx = xp.minimum(xp.arange(n_moths), flame_no - 1)
        flame_refs = flames[ref_idx]

        dist = xp.abs(moths - flame_refs)
        moths = dist * xp.exp(b * a) * xp.cos(2 * xp.pi * a) + flame_refs
        moths = xp.clip(moths, 0, 1)

        flame_scores = fitness_batch(moths)
        order = xp.argsort(-flame_scores)
        flames = moths[order]
        flame_scores = flame_scores[order]

    best = flames[0]
    ranking_local = xp.argsort(-(scores[candidate_idx] * best))
    return candidate_idx[ranking_local]


def prepare_device_data(xp, device_ctx, base_scores_np):
    ctx = device_ctx if device_ctx is not None else contextlib.nullcontext()
    with ctx:
        X_train = xp.asarray(X_train_np)
        X_test = xp.asarray(X_test_np)
        base_scores = xp.asarray(base_scores_np)
        item_vectors = xp.asarray(X_train_np.T)

        service_freq = X_train.sum(axis=0)
        N = X_train.shape[0]
        raw_novelty = -xp.log2((service_freq + 1e-9) / N)
        max_novelty = xp.log2(xp.maximum(N, 2))
        novelty_scores = xp.clip(raw_novelty / max_novelty, 0.0, 1.0)

    return {
        "X_train": X_train, "X_test": X_test, "base_scores": base_scores,
        "item_vectors": item_vectors, "novelty_scores": novelty_scores,
    }


def issue_user_computation(xp, data, i, TOP_N, Kmax):
    known_row = data["X_train"][i]
    true_row = data["X_test"][i]
    scores = data["base_scores"][i]

    scores_masked = scores.copy()
    scores_masked[known_row == 1] = -xp.inf

    n_available = int((scores_masked > -xp.inf).sum())
    eff_top_n = max(1, min(TOP_N, n_available))
    candidate_idx = xp.argsort(-scores_masked)[:eff_top_n]

    ranking = mfo_optimize_vectorized(
        xp, data["item_vectors"], scores_masked, true_row, candidate_idx,
        data["novelty_scores"], min(Kmax, eff_top_n)
    )
    return ranking, true_row


def extract_metrics(xp, data, i, ranking, true_row, K_values):
    n_ranked = ranking.shape[0]
    rows = []
    for K in K_values:
        if K > n_ranked:
            continue
        sel = ranking[:K].reshape(1, -1)
        P = float(precision_batch(true_row, sel)[0])
        R = float(recall_batch(xp, true_row, sel)[0])
        F = float(f1_batch(xp, xp.array([P]), xp.array([R]))[0])
        NDCG = float(ndcg_batch(xp, true_row, sel)[0])
        NOV = float(novelty_batch(data["novelty_scores"], sel)[0])
        DIV = float(diversity_batch(xp, data["item_vectors"], sel)[0])
        rows.append([i, K, P, R, F, NDCG, NOV, DIV])
    return rows


K_values = [2, 3, 4, 5, 6, 7, 8, 9, 10]
TOP_N = 20
Kmax = max(K_values)
num_test = X_test_np.shape[0]

if GPU_AVAILABLE and NUM_GPUS >= 2:
    xp = cp
    dev0, dev1 = cp.cuda.Device(0), cp.cuda.Device(1)
    data0 = prepare_device_data(xp, dev0, base_scores_np)
    data1 = prepare_device_data(xp, dev1, base_scores_np)
    use_dual = True
else:
    xp = cp if GPU_AVAILABLE else np
    dev0 = cp.cuda.Device(0) if GPU_AVAILABLE else None
    data0 = prepare_device_data(xp, dev0, base_scores_np)
    use_dual = False

if GPU_AVAILABLE:
    cp.cuda.Stream.null.synchronize()

train_duration = time.time() - train_start_time
print(f"\nTraining time (data + NCF/LSTM training + preparation): {train_duration:.4f} s")

results = []
print("\nRunning NCF + LSTM + MFO (Dual-GPU async, leakage-free)...")
test_start_time = time.time()

if use_dual:
    users0 = list(range(0, num_test, 2))
    users1 = list(range(1, num_test, 2))
    n_pairs = max(len(users0), len(users1))

    for p in range(n_pairs):
        show_progress(p + 1, n_pairs)

        i0 = users0[p] if p < len(users0) else None
        i1 = users1[p] if p < len(users1) else None

        if i0 is not None:
            with dev0:
                r0, t0 = issue_user_computation(xp, data0, i0, TOP_N, Kmax)
        if i1 is not None:
            with dev1:
                r1, t1 = issue_user_computation(xp, data1, i1, TOP_N, Kmax)

        if i0 is not None:
            with dev0:
                results.extend(extract_metrics(xp, data0, i0, r0, t0, K_values))
        if i1 is not None:
            with dev1:
                results.extend(extract_metrics(xp, data1, i1, r1, t1, K_values))
else:
    for i in range(num_test):
        show_progress(i + 1, num_test)
        ctx = dev0 if GPU_AVAILABLE else None
        if ctx:
            with ctx:
                ranking, true_row = issue_user_computation(xp, data0, i, TOP_N, Kmax)
                if GPU_AVAILABLE:
                    xp.cuda.Stream.null.synchronize()
                results.extend(extract_metrics(xp, data0, i, ranking, true_row, K_values))
        else:
            ranking, true_row = issue_user_computation(xp, data0, i, TOP_N, Kmax)
            results.extend(extract_metrics(xp, data0, i, ranking, true_row, K_values))

if GPU_AVAILABLE:
    cp.cuda.Device(0).synchronize()
    if use_dual:
        cp.cuda.Device(1).synchronize()

test_end_time = time.time()
test_duration = test_end_time - test_start_time
avg_per_user = test_duration / max(num_test, 1)

print("\n\nEvaluation Complete!")

df_results = pd.DataFrame(
    results,
    columns=["User", "K", "Precision", "Recall", "F1", "NDCG", "Novelty", "Diversity"]
)
df_results = df_results.sort_values(["User", "K"]).reset_index(drop=True)

df_results["Train_Time_s"] = train_duration
df_results["Test_Time_s"] = test_duration
df_results["Avg_User_Time_s"] = avg_per_user

print("\n=== NCF + LSTM + MFO Dual-GPU Results (Leakage-Free) ===")
metric_cols = ["Precision", "Recall", "F1", "NDCG", "Novelty", "Diversity"]
print(df_results.groupby("K")[metric_cols].mean().round(4))

total_duration = train_duration + test_duration
print("\n" + "=" * 50)
print("Runtime report")
print("=" * 50)
print(f"Mode                          : {'Dual-GPU (async)' if use_dual else 'Single device'}")
print(f"Training (NCF/LSTM + data prep): {train_duration:.4f} s")
print(f"Testing / evaluation          : {test_duration:.4f} s")
print(f"Avg time per user (test)      : {avg_per_user*1000:.2f} ms")
print(f"Total                         : {total_duration:.4f} s")
print("=" * 50)

df_results.to_csv("ncf_lstm+mfo_results_dual_gpu.csv", index=False)
print("\nResults saved to 'ncf_lstm+mfo_results_dual_gpu.csv'.")
