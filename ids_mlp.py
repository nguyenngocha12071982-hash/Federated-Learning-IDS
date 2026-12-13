"""
ids_mlp.py  -  Mục 2.3: Mô hình MLP phát hiện xâm nhập và huấn luyện cục bộ tại Client
Đề tài: Nghiên cứu Học liên kết (Federated Learning) cho hệ thống phát hiện xâm nhập IDS
Người thực hiện: Nguyễn Ngọc Hà

Nội dung:
  - MLP            : mạng nơ-ron truyền thẳng d -> 128 -> 64 -> C  (mục 2.3.1, 2.3.2)
  - get_parameters / set_parameters : chuyển tham số mô hình <-> list NumPy (giao tiếp với Flower)
  - make_loader    : tạo DataLoader từ mảng NumPy
  - train_local    : huấn luyện cục bộ E epoch; mu = 0 -> FedAvg, mu > 0 -> FedProx  (mục 2.3.3)
  - evaluate       : Loss, Accuracy, Precision, Recall, F1 (macro / weighted / theo lớp)
  - train_centralized : huấn luyện tập trung có early stopping (mục 2.5.1a)
  - train_local_only  : huấn luyện độc lập tại từng client (mục 2.5.1b)

Dữ liệu đầu vào (X, y) do phần 2.2 cung cấp: X đã chuẩn hóa StandardScaler (float32),
y đã mã hóa nhãn thành số nguyên 0..C-1.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Siêu tham số mặc định (khớp Bảng tham số ở mục 2.4.2)
# ---------------------------------------------------------------------------
HIDDEN = (128, 64)      # số nơ-ron hai lớp ẩn
DROPOUT = 0.2           # tỉ lệ Dropout
LOCAL_EPOCHS = 3        # E
BATCH_SIZE = 64         # B
LEARNING_RATE = 0.01    # eta
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định hạt giống để thí nghiệm lặp lại được."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 2.3.1 / 2.3.2  Kiến trúc mô hình
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """MLP hai lớp ẩn: d -> 128 -> 64 -> C (đầu ra là logit, softmax nằm trong hàm mất mát)."""

    def __init__(self, input_dim: int, num_classes: int,
                 hidden: Sequence[int] = HIDDEN, dropout: float = DROPOUT):
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        # Khởi tạo He (Kaiming) phù hợp với ReLU; bias = 0
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Chuyển đổi tham số <-> NumPy (Flower trao đổi tham số dưới dạng list[np.ndarray])
# ---------------------------------------------------------------------------
def get_parameters(model: nn.Module) -> List[np.ndarray]:
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_parameters(model: nn.Module, params: List[np.ndarray]) -> None:
    keys = model.state_dict().keys()
    state = {k: torch.tensor(np.asarray(v)) for k, v in zip(keys, params)}
    model.load_state_dict(state, strict=True)


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------
def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int = BATCH_SIZE,
                shuffle: bool = True, seed: int = SEED) -> DataLoader:
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                       torch.as_tensor(y, dtype=torch.long))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


def compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    """Trọng số nghịch đảo tần suất (tuỳ chọn, dùng khi mất cân bằng lớp mạnh)."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0                      # lớp vắng mặt tại client: tránh chia 0
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 2.3.3  Huấn luyện cục bộ tại Client  (ClientUpdate của FedAvg / FedProx)
# ---------------------------------------------------------------------------
def train_local(model: nn.Module, loader: DataLoader,
                epochs: int = LOCAL_EPOCHS, lr: float = LEARNING_RATE,
                device: Optional[torch.device] = None,
                global_params: Optional[List[np.ndarray]] = None, mu: float = 0.0,
                class_weights: Optional[torch.Tensor] = None
                ) -> Tuple[float, int]:
    """
    Huấn luyện `model` trên dữ liệu cục bộ.

    mu = 0                      : FedAvg   ->  loss = CE
    mu > 0 và có global_params  : FedProx  ->  loss = CE + (mu/2) * ||w - w_t||^2

    Trả về (loss trung bình trên bước cuối epoch cuối, số mẫu n_k).
    n_k dùng làm trọng số khi Server tổng hợp.
    """
    device = device or get_device()
    model.to(device).train()
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    # Bản sao mô hình toàn cục w_t, cố định trong suốt vòng huấn luyện cục bộ
    use_prox = mu > 0.0 and global_params is not None
    if use_prox:
        w_t = [torch.tensor(p, device=device) for p in global_params]

    n_k = len(loader.dataset)
    last_loss = 0.0
    for _ in range(epochs):
        running, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            if use_prox:
                prox = sum(torch.sum((p - g) ** 2)
                           for p, g in zip(model.parameters(), w_t))
                loss = loss + 0.5 * mu * prox
            loss.backward()
            optimizer.step()
            running += loss.item() * len(yb)
            seen += len(yb)
        last_loss = running / max(seen, 1)
    return last_loss, n_k


# ---------------------------------------------------------------------------
# Đánh giá
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, num_classes: int,
             device: Optional[torch.device] = None) -> Dict[str, object]:
    """Trả về loss, accuracy, precision/recall/F1 (macro và weighted), chỉ số theo lớp, ma trận nhầm lẫn."""
    device = device or get_device()
    model.to(device).eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, y_true, y_pred = 0.0, [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item()
        y_true.append(yb.cpu().numpy())
        y_pred.append(logits.argmax(1).cpu().numpy())
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    labels = list(range(num_classes))

    out: Dict[str, object] = {
        "loss": total_loss / len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = p, r, f
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    out["per_class"] = {"precision": p, "recall": r, "f1": f, "support": s}
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels)
    return out


# ---------------------------------------------------------------------------
# 2.5.1  Hai phương pháp cơ sở
# ---------------------------------------------------------------------------
def train_centralized(X_train, y_train, X_val, y_val, num_classes: int,
                      max_epochs: int = 50, patience: int = 5,
                      lr: float = LEARNING_RATE, batch_size: int = BATCH_SIZE,
                      class_weights: Optional[torch.Tensor] = None,
                      device: Optional[torch.device] = None
                      ) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """Huấn luyện tập trung; dừng sớm theo F1 macro trên tập validation. Trả về mô hình tốt nhất và lịch sử."""
    device = device or get_device()
    set_seed()
    model = MLP(X_train.shape[1], num_classes)
    tr = make_loader(X_train, y_train, batch_size, shuffle=True)
    va = make_loader(X_val, y_val, 1024, shuffle=False)
    best_f1, best_state, wait, history = -1.0, None, 0, []
    for ep in range(1, max_epochs + 1):
        loss, _ = train_local(model, tr, epochs=1, lr=lr, device=device,
                              class_weights=class_weights)
        m = evaluate(model, va, num_classes, device)
        history.append({"epoch": ep, "train_loss": loss, "val_loss": m["loss"],
                        "val_acc": m["accuracy"], "val_f1_macro": m["f1_macro"]})
        if m["f1_macro"] > best_f1 + 1e-6:
            best_f1, best_state, wait = m["f1_macro"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def train_local_only(client_data: List[Tuple[np.ndarray, np.ndarray]],
                     num_classes: int, epochs: int, lr: float = LEARNING_RATE,
                     batch_size: int = BATCH_SIZE,
                     device: Optional[torch.device] = None) -> List[nn.Module]:
    """Mỗi client tự huấn luyện một MLP riêng, không trao đổi tham số. Trả về danh sách mô hình."""
    device = device or get_device()
    models = []
    for k, (Xk, yk) in enumerate(client_data):
        set_seed(SEED + k)
        m = MLP(Xk.shape[1], num_classes)
        train_local(m, make_loader(Xk, yk, batch_size), epochs=epochs, lr=lr, device=device)
        models.append(m)
    return models
