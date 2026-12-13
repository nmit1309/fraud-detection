"""Bản nháp U_i:  U_i = a_i * [P_i(S) - P_i(local)] + t_i - c_i(eps_i)
P, a, k hiện là SỐ GIẢ; dạng hàm c_i cũng chỉ là tạm, nhóm cần chốt."""
from math import exp, inf, isclose
if __package__:          # import từ gốc repo: incentive.utility
    from .shapley import shapley
else:                    # chạy trực tiếp: python incentive/utility.py
    from shapley import shapley

def privacy_cost(eps, k, tau=4.0):
    """Tăng theo eps, chặn trên bởi k (khi eps = inf, tức không dùng DP)."""
    return k * (1 - exp(-eps / tau))

def utilities(S, eps, P, a, k):
    """S: các ngân hàng tham gia; P(i, T, eps): hiệu quả của i trong liên minh T."""
    S = list(S)
    if len(S) < 2:                      # một mình = local, không chia sẻ gì
        return {i: {"gain": 0.0, "t": 0.0, "cost": 0.0, "U": 0.0} for i in S}

    def gain(i, T):
        return a[i] * (P(i, T, eps) - P(i, frozenset([i]), eps))

    def v(T):                           # tổng lợi ích mà liên minh T tạo ra
        return sum(gain(i, T) for i in T) if len(T) > 1 else 0.0

    phi = shapley(S, v)
    out = {}
    for i in S:
        g = gain(i, frozenset(S))
        t = phi[i] - g                  # chuyển khoản, tổng bằng 0
        c = privacy_cost(eps[i], k[i])
        out[i] = {"gain": g, "t": t, "cost": c, "U": g + t - c}
    return out

def P_gia(i, T, eps):
    base = {"A": 0.70, "B": 0.55, "C": 0.40}[i]
    if len(T) < 2:
        return base
    quality = sum(1 - exp(-eps[j] / 2) for j in T if j != i)
    return base + (1 - base) * 0.2 * quality

if __name__ == "__main__":
    a = {"A": 10, "B": 10, "C": 10}
    k = {"A": 0.3, "B": 0.3, "C": 0.3}
    for e in (0.5, 4, inf):
        res = utilities("ABC", dict.fromkeys("ABC", e), P_gia, a, k)
        assert isclose(sum(r["t"] for r in res.values()), 0, abs_tol=1e-9)
        print(f"eps = {e}")
        for i, r in res.items():
            print(" ", i, {key: round(x, 3) for key, x in r.items()},
                  "tham gia" if r["U"] >= 0 else "rời")
