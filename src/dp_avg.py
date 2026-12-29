"""Trung bình tham số của mô hình toàn cục ở K vòng cuối (docs/EXT_PROTOCOL_4.md).

Mọi mô hình trung gian đã nằm trong bảo đảm DP của accountant cộng dồn, nên trung bình là hậu xử lý, không tốn thêm ε.
"""


class Averager:
    """update_hook của run_federated: ở vòng r, `state` là w_{r-1}. Giữ w_{T-K+1} … w_{T-1}; w_T đưa vào average()."""

    def __init__(self, rounds, k):
        if not 1 <= k <= rounds:
            raise ValueError(f"cần 1 <= K <= số vòng, nhận K={k}, T={rounds}")
        self.first, self.k, self.sum, self.n = rounds - k + 2, k, None, 0

    def __call__(self, rnd, state, locals_):
        if rnd >= self.first:
            self._add(state)

    def _add(self, state):
        self.sum = ({k: v.detach().double().clone() for k, v in state.items()} if self.sum is None
                    else {k: self.sum[k] + v.detach().double() for k, v in state.items()})
        self.n += 1

    def average(self, final_state):
        self._add(final_state)
        if self.n != self.k:
            raise RuntimeError(f"Trung bình {self.n} mô hình, cần {self.k}")
        return {k: (self.sum[k] / self.n).to(v.dtype) for k, v in final_state.items()}
