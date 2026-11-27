import os
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEED = 42
DEEPFM_USE_FEATURES = True
K_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10]
PRINT_EVERY = 10

DATA_FILE = "healthcare_iot_target_dataset_5000.csv"
DATA_CANDIDATES = [
    "/kaggle/input/datasets/ziya07/healthcare-iot-data/" + DATA_FILE,
    "/kaggle/input/healthcare-iot-data/" + DATA_FILE,
    os.path.join("data", DATA_FILE),
    DATA_FILE,
]


def find_data_path():
    for p in DATA_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Dataset not found. Put '{DATA_FILE}' in one of: {DATA_CANDIDATES}"
    )


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

df = pd.read_csv(find_data_path())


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
        if mask.any():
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
    "Heart_Rate (bpm)", "Battery_Level (%)",
]
raw_features_np = df[feature_cols].values.astype(np.float32)
raw_features_np = (raw_features_np - raw_features_np.mean(axis=0)) / (raw_features_np.std(axis=0) + 1e-9)
if not DEEPFM_USE_FEATURES:
    raw_features_np = np.zeros_like(raw_features_np)


def train_test_split_interactions(matrix, test_ratio=0.2, seed=SEED):
    rng = np.random.default_rng(seed)
    train = matrix.copy()
    test = np.zeros_like(matrix)
    for i in range(matrix.shape[0]):
        items = np.where(matrix[i] == 1)[0]
        if items.size == 0:
            continue
        n_test = max(1, int(len(items) * test_ratio))
        test_items = rng.choice(items, n_test, replace=False)
        train[i, test_items] = 0
        test[i, test_items] = 1
    return train, test


X_train_np, X_test_np = train_test_split_interactions(service_matrix_np)
num_users, num_services = X_train_np.shape
num_features = raw_features_np.shape[1]
print(f"Users: {num_users} | Services: {num_services} | Features: {num_features}")

service_freq = X_train_np.sum(axis=0)
raw_novelty = -np.log2((service_freq + 1e-9) / num_users)
max_novelty = np.log2(max(num_users, 2))
novelty_scores = np.clip(raw_novelty / max_novelty, 0.0, 1.0).astype(np.float32)
item_vectors = X_train_np.T.astype(np.float32)


def precision_batch(true_b, sel_b):
    hits = np.take_along_axis(true_b, sel_b, axis=1)
    return hits.sum(axis=1) / sel_b.shape[1]


def recall_batch(true_b, sel_b):
    hits = np.take_along_axis(true_b, sel_b, axis=1)
    n_rel = np.maximum(true_b.sum(axis=1), 1)
    return hits.sum(axis=1) / n_rel


def f1_batch(P, R):
    denom = P + R
    return np.where(denom > 0, 2 * P * R / np.where(denom > 0, denom, 1), 0.0)


def ndcg_batch(true_b, sel_b):
    K = sel_b.shape[1]
    discount = 1.0 / np.log2(np.arange(K) + 2)
    hits = np.take_along_axis(true_b, sel_b, axis=1)
    dcg = (hits * discount).sum(axis=1)
    ideal = np.sort(true_b, axis=1)[:, ::-1][:, :K]
    idcg = (ideal * discount).sum(axis=1)
    return np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1), 0.0)


def novelty_batch(sel_b):
    return novelty_scores[sel_b].mean(axis=1)


def diversity_batch(sel_b):
    K = sel_b.shape[1]
    if K < 2:
        return np.zeros(sel_b.shape[0])
    V = item_vectors[sel_b]
    Vn = V / (np.linalg.norm(V, axis=2, keepdims=True) + 1e-9)
    sim = np.einsum("mid,mjd->mij", Vn, Vn)
    iu, ju = np.triu_indices(K, k=1)
    return 1 - sim[:, iu, ju].mean(axis=1)


METRIC_COLS = ["Precision", "Recall", "F1", "NDCG", "Novelty", "Diversity"]


def evaluate_and_save(predict_fn, model_label, out_csv, train_duration):
    t0 = time.time()
    scores = np.array(predict_fn(), dtype=np.float32)
    scores[X_train_np == 1] = -np.inf
    ranking_full = np.argsort(-scores, axis=1)[:, :max(K_VALUES)]
    test_duration = time.time() - t0
    avg_per_user = test_duration / max(num_users, 1)

    frames = []
    for K in K_VALUES:
        sel = ranking_full[:, :K]
        P = precision_batch(X_test_np, sel)
        R = recall_batch(X_test_np, sel)
        frames.append(pd.DataFrame({
            "User": np.arange(num_users), "K": K,
            "Precision": P, "Recall": R, "F1": f1_batch(P, R),
            "NDCG": ndcg_batch(X_test_np, sel),
            "Novelty": novelty_batch(sel),
            "Diversity": diversity_batch(sel),
        }))
    df_results = pd.concat(frames, ignore_index=True)
    df_results["Model"] = model_label
    df_results.to_csv(out_csv, index=False)

    per_k = df_results.groupby("K")[METRIC_COLS].mean().round(4)
    print(f"\n--- Results for {model_label} (average per K) ---")
    print(per_k)
    print(f"Train: {train_duration:.4f}s | Test (inference+ranking): {test_duration:.4f}s | "
          f"Avg/user: {avg_per_user * 1000:.3f}ms")
    print(f"Saved to '{out_csv}'")

    timing = {"Model": model_label, "Train_Time_s": train_duration,
              "Test_Time_s": test_duration, "Avg_User_Time_ms": avg_per_user * 1000}
    return df_results, timing


def train_item_cf():
    X = X_train_np
    Xn = X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)
    sim = Xn.T @ Xn
    np.fill_diagonal(sim, 0.0)
    denom = np.abs(sim).sum(axis=0, keepdims=True) + 1e-9

    def predict():
        return ((X @ sim) / denom).astype(np.float32)

    return predict


class MFModel(nn.Module):
    def __init__(self, n_users, n_services, emb_dim=32):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_services, emb_dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Parameter(torch.zeros(n_services))
        self.global_bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        nn.init.zeros_(self.user_bias.weight)

    def forward(self, user_ids):
        u = self.user_emb(user_ids)
        ub = self.user_bias(user_ids).squeeze(-1)
        logits = u @ self.item_emb.weight.T
        return logits + ub.unsqueeze(1) + self.item_bias.unsqueeze(0) + self.global_bias


def train_mf(num_epochs=300, lr=1e-2, weight_decay=1e-6):
    model = MFModel(num_users, num_services, emb_dim=32).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    all_ids = torch.arange(num_users, dtype=torch.long, device=DEVICE)
    y = torch.from_numpy(X_train_np).float().to(DEVICE)

    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        loss = criterion(model(all_ids), y)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % PRINT_EVERY == 0 or epoch == 0:
            print(f"  [MF] epoch {epoch + 1:>3}/{num_epochs} - loss: {loss.item():.4f}")

    model.eval()

    def predict():
        with torch.no_grad():
            return torch.sigmoid(model(all_ids)).cpu().numpy()

    return predict


class NCFModel(nn.Module):
    def __init__(self, n_users, n_services, gmf_dim=16, mlp_dim=16,
                 mlp_layers=(64, 32, 16), dropout=0.2):
        super().__init__()
        self.n_services = n_services
        self.user_emb_gmf = nn.Embedding(n_users, gmf_dim)
        self.item_emb_gmf = nn.Embedding(n_services, gmf_dim)
        self.user_emb_mlp = nn.Embedding(n_users, mlp_dim)
        self.item_emb_mlp = nn.Embedding(n_services, mlp_dim)

        layers, prev = [], mlp_dim * 2
        for h in mlp_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(gmf_dim + prev, 1)

        for emb in [self.user_emb_gmf, self.item_emb_gmf, self.user_emb_mlp, self.item_emb_mlp]:
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, user_ids):
        B, S = user_ids.shape[0], self.n_services
        gmf = self.user_emb_gmf(user_ids).unsqueeze(1) * self.item_emb_gmf.weight.unsqueeze(0)

        u = self.user_emb_mlp(user_ids).unsqueeze(1).expand(B, S, -1)
        i = self.item_emb_mlp.weight.unsqueeze(0).expand(B, S, -1)
        mlp_out = self.mlp(torch.cat([u, i], dim=-1).reshape(B * S, -1)).reshape(B, S, -1)

        return self.out(torch.cat([gmf, mlp_out], dim=-1)).squeeze(-1)


def make_loader(tensors, batch_size):
    g = torch.Generator()
    g.manual_seed(SEED)
    ds = torch.utils.data.TensorDataset(*tensors)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)


def train_ncf(num_epochs=100, batch_size=256, lr=1e-3, weight_decay=1e-5):
    model = NCFModel(num_users, num_services).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    loader = make_loader(
        (torch.arange(num_users, dtype=torch.long), torch.from_numpy(X_train_np).float()), batch_size
    )

    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for ub, yb in loader:
            ub, yb = ub.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(ub), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * ub.size(0)
        if (epoch + 1) % PRINT_EVERY == 0 or epoch == 0:
            print(f"  [NCF] epoch {epoch + 1:>3}/{num_epochs} - loss: {epoch_loss / num_users:.4f}")

    model.eval()
    all_ids = torch.arange(num_users, dtype=torch.long, device=DEVICE)

    def predict():
        with torch.no_grad():
            return torch.sigmoid(model(all_ids)).cpu().numpy()

    return predict


class DeepFMModel(nn.Module):
    def __init__(self, n_services, n_features, emb_dim=16, mlp_layers=(64, 32, 16), dropout=0.2):
        super().__init__()
        self.n_services, self.n_features, self.emb_dim = n_services, n_features, emb_dim

        self.item_emb = nn.Embedding(n_services, emb_dim)
        self.item_linear = nn.Embedding(n_services, 1)
        self.feat_emb = nn.Parameter(torch.randn(n_features, emb_dim) * 0.02)
        self.feat_linear = nn.Parameter(torch.zeros(n_features))
        self.global_bias = nn.Parameter(torch.zeros(1))

        layers, prev = [], (1 + n_features) * emb_dim
        for h in mlp_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.deep = nn.Sequential(*layers)

        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.zeros_(self.item_linear.weight)

    def forward(self, x_feat):
        B, S, F, d = x_feat.shape[0], self.n_services, self.n_features, self.emb_dim

        item_field = self.item_emb.weight.unsqueeze(0).expand(B, S, d)
        feat_field = (x_feat.unsqueeze(-1) * self.feat_emb.unsqueeze(0)).unsqueeze(1).expand(B, S, F, d)
        full_fields = torch.cat([item_field.unsqueeze(2), feat_field], dim=2)

        sum_sq = (full_fields.sum(dim=2) ** 2).sum(dim=-1)
        sq_sum = (full_fields ** 2).sum(dim=(2, 3))
        fm_2nd = 0.5 * (sum_sq - sq_sum)

        fm_1st = (self.item_linear.weight.squeeze(-1).unsqueeze(0)
                  + (x_feat @ self.feat_linear).unsqueeze(1) + self.global_bias)

        deep_out = self.deep(full_fields.reshape(B * S, -1)).reshape(B, S)
        return fm_1st + fm_2nd + deep_out


def train_deepfm(num_epochs=100, batch_size=256, lr=1e-3, weight_decay=1e-5):
    model = DeepFMModel(num_services, num_features).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    X_t = torch.from_numpy(raw_features_np).float()
    loader = make_loader((X_t, torch.from_numpy(X_train_np).float()), batch_size)

    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        if (epoch + 1) % PRINT_EVERY == 0 or epoch == 0:
            print(f"  [DeepFM] epoch {epoch + 1:>3}/{num_epochs} - loss: {epoch_loss / num_users:.4f}")

    model.eval()
    X_dev = X_t.to(DEVICE)

    def predict():
        with torch.no_grad():
            return torch.sigmoid(model(X_dev)).cpu().numpy()

    return predict


if __name__ == "__main__":
    models = [
        ("ItemCF", "Item-based Collaborative Filtering", lambda: train_item_cf(),
         "baseline_itemcf_results.csv"),
        ("MF", "Matrix Factorization", lambda: train_mf(),
         "baseline_mf_results.csv"),
        ("NCF", "Neural Collaborative Filtering (NeuMF)", lambda: train_ncf(),
         "baseline_ncf_results.csv"),
        ("DeepFM", "DeepFM", lambda: train_deepfm(),
         "baseline_deepfm_results.csv"),
    ]

    all_results, all_timing = [], []
    for idx, (label, title, trainer, out_csv) in enumerate(models, start=1):
        print("\n" + "#" * 60)
        print(f"### Model {idx}/{len(models)}: {title}")
        print("#" * 60)
        set_seed()
        t0 = time.time()
        predict_fn = trainer()
        train_time = time.time() - t0
        print(f"{label} training time: {train_time:.4f} seconds")
        res, timing = evaluate_and_save(predict_fn, label, out_csv, train_time)
        all_results.append(res)
        all_timing.append(timing)

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv("all_models_results.csv", index=False)

    summary = combined.groupby(["Model", "K"])[METRIC_COLS].mean().round(4)
    summary.to_csv("all_models_summary.csv")
    pd.DataFrame(all_timing).round(4).to_csv("all_models_timing.csv", index=False)

    print("\n" + "=" * 70)
    print("=== Results per model and K ===")
    print("=" * 70)
    print(summary)
    print("\nSaved: all_models_results.csv, all_models_summary.csv, all_models_timing.csv")
