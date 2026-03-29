# Pipeline Step 5: Neural Network (MLP) Training & Evaluation
"""
nn_model.py — Simple MLP regressor for kcat prediction.

Designed to work with any feature set (physchem, ESM, combined).
Uses the same fold column as the XGBoost pipeline.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int] = (128, 64, 32),
                 dropout: float = 0.3):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _make_tensors(X, y, scaler=None, fit_scaler=False):
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    if fit_scaler:
        scaler.fit(X)
    if scaler is not None:
        X = scaler.transform(X)
    return torch.tensor(X), torch.tensor(y)


def _train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


def _eval(model, X_tensor, y_tensor, device):
    model.eval()
    with torch.no_grad():
        preds = model(X_tensor.to(device)).cpu().numpy()
    y_np = y_tensor.numpy()
    return {
        "rmse": float(root_mean_squared_error(y_np, preds)),
        "mae":  float(mean_absolute_error(y_np, preds)),
        "r2":   float(r2_score(y_np, preds)),
        "n":    int(len(y_np)),
    }


def train_mlp(X_train, y_train, X_val, y_val,
              input_dim: int,
              hidden_dims: tuple = (128, 64, 32),
              dropout: float = 0.3,
              lr: float = 1e-3,
              batch_size: int = 256,
              max_epochs: int = 300,
              patience: int = 30,
              device: str = "cpu") -> tuple:
    """Train MLP with early stopping. Returns (model, scaler, val_metrics)."""
    scaler = StandardScaler()
    X_tr, y_tr = _make_tensors(X_train, y_train, scaler, fit_scaler=True)
    X_vl, y_vl = _make_tensors(X_val, y_val, scaler)

    model = MLP(input_dim, list(hidden_dims), dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-5
    )
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)

    best_val_rmse = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(max_epochs):
        _train_epoch(model, loader, optimizer, criterion, device)
        val_metrics = _eval(model, X_vl, y_vl, device)
        scheduler.step(val_metrics["rmse"])

        if val_metrics["rmse"] < best_val_rmse - 1e-5:
            best_val_rmse = val_metrics["rmse"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, scaler, _eval(model, X_vl, y_vl, device)


# ---------------------------------------------------------------------------
# CV + final training (mirrors model.py interface)
# ---------------------------------------------------------------------------

def train_cv_mlp(pairs_df, config: dict, device: str = "cpu") -> list[dict]:
    """5-fold CV with MLP. Returns per-fold metric dicts."""
    feature_cols = config["feature_cols"]
    n_folds = config["n_folds"]
    nn_cfg = config.get("nn", {})

    clean = pairs_df.dropna(subset=feature_cols + ["delta_log10kcat", "fold"]).copy()
    train_val = clean[clean["fold"] < n_folds]

    results = []
    for val_fold in range(n_folds):
        tr = train_val[train_val["fold"] != val_fold]
        vl = train_val[train_val["fold"] == val_fold]

        _, _, metrics = train_mlp(
            tr[feature_cols].values, tr["delta_log10kcat"].values,
            vl[feature_cols].values, vl["delta_log10kcat"].values,
            input_dim=len(feature_cols),
            hidden_dims=nn_cfg.get("hidden_dims", (128, 64, 32)),
            dropout=nn_cfg.get("dropout", 0.3),
            lr=nn_cfg.get("lr", 1e-3),
            batch_size=nn_cfg.get("batch_size", 256),
            max_epochs=nn_cfg.get("max_epochs", 300),
            patience=nn_cfg.get("patience", 30),
            device=device,
        )
        metrics["fold"] = val_fold
        print(f"  Fold {val_fold}: RMSE={metrics['rmse']:.4f}  R²={metrics['r2']:.4f}")
        results.append(metrics)

    return results


def train_final_mlp(pairs_df, config: dict, device: str = "cpu") -> tuple:
    """Train on all CV folds, evaluate on test fold. Returns (model, scaler, metrics)."""
    feature_cols = config["feature_cols"]
    n_folds = config["n_folds"]
    test_fold = config["test_fold"]
    nn_cfg = config.get("nn", {})

    clean = pairs_df.dropna(subset=feature_cols + ["delta_log10kcat", "fold"]).copy()
    train_val = clean[clean["fold"] < n_folds]
    test = clean[clean["fold"] == test_fold]

    # Use last CV fold as early stopping monitor during final training
    monitor_fold = n_folds - 1
    tr = train_val[train_val["fold"] != monitor_fold]
    vl = train_val[train_val["fold"] == monitor_fold]

    model, scaler, _ = train_mlp(
        tr[feature_cols].values, tr["delta_log10kcat"].values,
        vl[feature_cols].values, vl["delta_log10kcat"].values,
        input_dim=len(feature_cols),
        hidden_dims=nn_cfg.get("hidden_dims", (128, 64, 32)),
        dropout=nn_cfg.get("dropout", 0.3),
        lr=nn_cfg.get("lr", 1e-3),
        batch_size=nn_cfg.get("batch_size", 256),
        max_epochs=nn_cfg.get("max_epochs", 300),
        patience=nn_cfg.get("patience", 30),
        device=device,
    )

    X_test, y_test = _make_tensors(test[feature_cols].values,
                                   test["delta_log10kcat"].values, scaler)
    test_metrics = _eval(model, X_test, y_test, device)
    return model, scaler, test_metrics
