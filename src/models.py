"""Các model dùng chung. train_model trả về (hàm p(x) = xác suất gian lận, model đã train)."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn
from xgboost import XGBClassifier


class MLP(nn.Module):
    """Không dùng BatchNorm để sau này gắn được Opacus."""

    def __init__(self, n_in: int = 30):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def predict_mlp(model, x) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(x, dtype=torch.float32))).numpy()


def _train_mlp(xtr, ytr, xv, yv, seed, epochs, lr, batch, patience, reset_optimizer=False):
    """reset_optimizer=True: tạo Adam mới đầu mỗi epoch (moment và bộ đếm bước về 0), như FedAvg tạo
    optimizer mới mỗi vòng. Chỉ để chẩn đoán (configs/e1_local_ep100_adamreset.yaml). Không ghi khoá
    này vào config thì mã băm run_id cũ không đổi."""
    torch.manual_seed(seed)
    model = MLP(xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    x, y = torch.tensor(xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    best, state, wait = -1.0, None, 0
    model.epochs_run, model.best_epoch = 0, None  # chỉ để chẩn đoán, không vào kết quả
    for ep in range(1, epochs + 1):
        model.epochs_run = ep
        if reset_optimizer and ep > 1:
            opt = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        for idx in torch.randperm(len(x)).split(batch):
            opt.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
        # patience=None: luôn lấy epoch cuối; val không có ca dương: không theo dõi được
        if patience is None or yv.sum() == 0:
            continue
        score = average_precision_score(yv, predict_mlp(model, xv))
        if score > best:
            best, wait, model.best_epoch = score, 0, ep
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if state:
        model.load_state_dict(state)
    return (lambda z: predict_mlp(model, z)), model


def train_model(name, xtr, ytr, xv, yv, seed, params):
    """params: mục baselines.<name> trong config."""
    if len(np.unique(ytr)) < 2:  # ngân hàng không có ca gian lận để học
        return (lambda z: np.zeros(len(z))), None
    if name == "mlp":
        return _train_mlp(xtr, ytr, xv, yv, seed, **params)
    if name == "logreg":
        m = LogisticRegression(**params).fit(xtr, ytr)
    elif name == "xgboost":
        params = dict(params)
        n_no_val, stop = params.pop("n_estimators_no_val"), yv.sum() > 0
        if not stop:  # không có ca dương trong val để dừng sớm
            params.update(n_estimators=n_no_val, early_stopping_rounds=None)
        m = XGBClassifier(eval_metric="aucpr", random_state=seed, **params)
        m.fit(xtr, ytr, eval_set=[(xv, yv)] if stop else None, verbose=False)
    else:
        raise ValueError(f"model không hợp lệ: {name}")
    return (lambda z: m.predict_proba(z)[:, 1]), m
