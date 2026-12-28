"""3 dạng chi phí riêng tư c(eps). Mọi dạng đều: tăng theo eps, c(0)=0, c(EPS_MAX)=k.
Các dạng này là GIẢ ĐỊNH mô hình, nhóm cần chọn và biện minh."""
import numpy as np

# Mốc chuẩn hoá, bằng eps_cap trong configs/e6.yaml (run_e6.py đặt lại theo config). Phải LỚN HƠN eps lớn nhất
# trong lưới (8), nếu không thì eps = 8 và không DP có cùng chi phí k.
EPS_MAX = 16.0

def cost_linear(eps, k=1.0):
    """Rủi ro tăng đều theo eps."""
    return k * np.minimum(eps, EPS_MAX) / EPS_MAX

def cost_log(eps, k=1.0):
    """Tăng nhanh lúc eps nhỏ, chậm dần khi eps lớn."""
    return k * np.log1p(np.minimum(eps, EPS_MAX)) / np.log1p(EPS_MAX)

def cost_saturating(eps, k=1.0, tau=2.0):
    """Gần như tối đa khi eps đủ lớn (bão hòa); tau càng nhỏ càng bão hòa sớm."""
    e = np.minimum(eps, EPS_MAX)
    return k * (1 - np.exp(-e / tau)) / (1 - np.exp(-EPS_MAX / tau))

FORMS = {"tuyến tính": cost_linear, "logarit": cost_log, "bão hòa": cost_saturating}

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eps = np.linspace(0, EPS_MAX, 200)
    for name, f in FORMS.items():
        plt.plot(eps, f(eps), label=name)
        assert np.isclose(f(0.0), 0) and np.isclose(f(EPS_MAX), 1)
        assert np.all(np.diff(f(eps)) >= 0)
    plt.xlabel("ε (lớn = ít riêng tư)")
    plt.ylabel("chi phí riêng tư c(ε) / k")
    plt.legend()
    plt.tight_layout()
    plt.savefig("privacy_cost.png", dpi=150)
    print("OK")

# NOTES:
# Tuyến tính: rủi ro lộ thông tin tăng đều.
# Logarit: ε nhỏ đã giúp rất nhiều, ε lớn thì lợi thêm ít.
# Bão hòa: bảo vệ gần như mất hẳn khi ε đủ lớn.