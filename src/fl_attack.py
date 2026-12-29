"""Điểm tấn công của kẻ thấy quá trình học liên kết (docs/EXT_PROTOCOL_3.md).

m(w; x, y) = (2y - 1)·logit. Với mẫu ứng viên của ngân hàng b:
  participant  trung bình m(w_r) qua các vòng 1..T: mọi bên tham gia đều nhận mô hình toàn cục mỗi vòng
  server       tổng qua các vòng của m(w_{b,r}) - m(w_{r-1}): mẫu được khớp thêm bao nhiêu khi b train
Chỉ quan sát: không sửa trọng số, không dùng bộ sinh ngẫu nhiên, nên kết quả train không đổi.
"""
import numpy as np
import torch

from models import MLP

LEVELS = ("participant", "server")


class Observer:
    """Dùng làm update_hook của run_federated; `cand`: {bank: (x, y)} các mẫu cần đoán."""

    def __init__(self, cand):
        self.x = {b: torch.as_tensor(x, dtype=torch.float32) for b, (x, _) in cand.items()}
        self.sign = {b: 2 * np.asarray(y, float) - 1 for b, (_, y) in cand.items()}
        self.sum = {k: {b: np.zeros(len(s)) for b, s in self.sign.items()} for k in LEVELS}
        self.rounds = 0
        self.model = None

    def margin(self, state, b):
        if self.model is None:
            rng = torch.get_rng_state()  # khởi tạo MLP dùng bộ sinh toàn cục: trả lại như cũ
            self.model = MLP(self.x[b].shape[1])
            torch.set_rng_state(rng)
        self.model.load_state_dict(state)
        with torch.no_grad():
            return self.sign[b] * self.model(self.x[b]).numpy().astype(float)

    def __call__(self, rnd, state, locals_):
        self.rounds = rnd
        for b in self.x:
            m = self.margin(state, b)
            self.sum["server"][b] += self.margin(locals_[b], b) - m
            if rnd > 1:  # đầu vòng 1 là khởi tạo ngẫu nhiên, chưa train
                self.sum["participant"][b] += m

    def scores(self, final_state):
        """{mức: {bank: điểm}}; final_state là mô hình sau vòng cuối."""
        return {"server": self.sum["server"],
                "participant": {b: (self.sum["participant"][b] + self.margin(final_state, b)) / self.rounds
                                for b in self.x}}
