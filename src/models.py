"""PyTorch LSTM and GRU base learners for Paper B (Mienye & Sun, 2023)."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FraudLSTM(nn.Module):
    """Single-layer LSTM treating 30 features as a (30, 1) sequence."""

    def __init__(
        self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 1
    ) -> None:
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.forward_logits(x))


class FraudGRU(nn.Module):
    """Single-layer GRU treating 30 features as a (30, 1) sequence."""

    def __init__(
        self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 1
    ) -> None:
        super().__init__()
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.forward_logits(x))


def build_rnn_model(model_type: str, device: torch.device | None = None) -> nn.Module:
    key = model_type.lower()
    if key == "lstm":
        model: nn.Module = FraudLSTM(input_size=1, hidden_size=64, num_layers=1)
    elif key == "gru":
        model = FraudGRU(input_size=1, hidden_size=64, num_layers=1)
    else:
        raise ValueError(f"Unsupported RNN model_type: {model_type}")
    if device is None:
        device = get_device()
    return model.to(device)


def train_rnn_model(
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 42,
    device: torch.device | None = None,
    label: str = "",
    grad_clip: float | None = None,
    pos_weight: float | None = None,
) -> nn.Module:
    """Train FraudLSTM or FraudGRU with Adam + BCE (or weighted BCEWithLogits)."""
    if device is None:
        device = get_device()
    set_seed(seed)

    model = build_rnn_model(model_type, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if pos_weight is not None:
        pw = torch.tensor([pos_weight], dtype=torch.float32, device=device)
        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        criterion = nn.BCELoss()

    X_np = np.ascontiguousarray(X_train, dtype=np.float32)
    y_np = np.ascontiguousarray(y_train, dtype=np.float32)
    X_tensor = torch.from_numpy(X_np).unsqueeze(-1).to(device)
    y_tensor = torch.from_numpy(y_np).to(device)

    n_samples = X_tensor.shape[0]
    tag = f" [{label}]" if label else ""

    model.train()
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        perm = torch.randperm(n_samples, device=device)
        running_loss = 0.0
        seen = 0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tensor[idx]
            yb = y_tensor[idx]

            optimizer.zero_grad()
            if pos_weight is not None:
                logits = model.forward_logits(xb)
                loss = criterion(logits, yb)
            else:
                probs = model(xb)
                # Guard against exact 0/1 float32 saturation in BCELoss
                loss = criterion(probs.clamp(1e-7, 1.0 - 1e-7), yb)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            bs = yb.shape[0]
            running_loss += float(loss.item()) * bs
            seen += bs

        avg_loss = running_loss / max(seen, 1)
        print(
            f"    {model_type.upper()}{tag} epoch {epoch}/{epochs} "
            f"- loss: {avg_loss:.5f} ({time.perf_counter() - t_ep:.1f}s)",
            flush=True,
        )

    print(
        f"    {model_type.upper()}{tag} training finished in "
        f"{time.perf_counter() - t_start:.1f}s",
        flush=True,
    )
    model.eval()
    return model


def predict_proba_rnn(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> np.ndarray:
    """Return positive-class probabilities as a 1D float32 numpy array."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    X_np = np.ascontiguousarray(X, dtype=np.float32)
    X_tensor = torch.from_numpy(X_np).unsqueeze(-1)
    n_samples = X_tensor.shape[0]
    preds = np.empty(n_samples, dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            xb = X_tensor[start:end].to(device, non_blocking=(device.type == "cuda"))
            out = model(xb)
            preds[start:end] = out.detach().cpu().numpy().astype(np.float32)

    return preds


def save_rnn_state(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_rnn_state(
    model_type: str, path: Path, device: torch.device | None = None
) -> nn.Module:
    if device is None:
        device = get_device()
    model = build_rnn_model(model_type, device=device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
