"""Các model dùng chung. train_model trả về hàm p(x) = xác suất gian lận."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn
from xgboost import XGBClassifier

MODELS = ["logreg", "xgboost", "mlp"]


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


def _train_mlp(xtr, ytr, xv, yv, seed, epochs=30, lr=1e-3, batch=512, patience=5):
    torch.manual_seed(seed)
    model = MLP(xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    x, y = torch.tensor(xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    best, state, wait = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x)).split(batch):
            opt.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
        if yv.sum() == 0:  # không có ca dương để theo dõi: train đủ epoch
            continue
        score = average_precision_score(yv, predict_mlp(model, xv))
        if score > best:
            best, wait = score, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if state:
        model.load_state_dict(state)
    return lambda z: predict_mlp(model, z)


def train_model(name, xtr, ytr, xv, yv, seed):
    if len(np.unique(ytr)) < 2:  # ngân hàng không có ca gian lận để học
        return lambda z: np.zeros(len(z))
    if name == "mlp":
        return _train_mlp(xtr, ytr, xv, yv, seed)
    if name == "logreg":
        m = LogisticRegression(max_iter=2000).fit(xtr, ytr)
    else:
        stop = yv.sum() > 0
        m = XGBClassifier(
            n_estimators=600 if stop else 200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr",
            early_stopping_rounds=50 if stop else None, random_state=seed, n_jobs=-1)
        m.fit(xtr, ytr, eval_set=[(xv, yv)] if stop else None, verbose=False)
    return lambda z: m.predict_proba(z)[:, 1]
