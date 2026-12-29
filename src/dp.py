"""DP-SGD mức mẫu (sample-level) cho client FL: lập kế hoạch nhiễu và kế toán epsilon.

Mô hình đe doạ và cách tính:
  - DP MỨC MẪU: hai tập train của một ngân hàng được coi là kề nhau nếu khác đúng một giao
    dịch. Mỗi ngân hàng i tự bảo vệ dữ liệu của mình với (epsilon_i, delta).
  - Mỗi bước SGD lấy batch bằng Poisson sampling, tỉ lệ q_i = batch_size / n_i; gradient từng
    mẫu được cắt về chuẩn <= C (max_grad_norm), rồi cộng nhiễu N(0, (sigma_i * C)^2).
  - Một accountant RDP cho mỗi ngân hàng, cộng dồn qua MỌI vòng (không reset mỗi vòng).
    Tổng số bước T_i = rounds * local_epochs * round(1 / q_i).
  - Các ngân hàng giữ dữ liệu rời nhau, nên epsilon toàn hệ = max_i epsilon_i
    (parallel composition); cột eps_actual_max trong CSV chính là số này.
  - Ngoài ngân sách: chọn ngưỡng/val gộp, chọn siêu tham số (xem LIMITATIONS.md).

dp_mode:
  off        không DP, train y như E1 (shuffle + chia batch). run_id cũ không đổi.
  clip_only  Poisson sampling + cắt gradient từng mẫu, sigma = 0. Baseline epsilon = inf.
  dp         như clip_only, cộng nhiễu sigma_i. sigma_i tính từ target_epsilon_i, hoặc lấy
             thẳng noise_multiplier nếu config cho sẵn (khi đó chỉ ghi lại eps_actual).
"""
import math

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

DP_MODES = ("off", "clip_only", "dp")
DP_KEYS = ("target_epsilon", "noise_multiplier", "max_grad_norm", "delta")


def per_bank(value, n_banks: int) -> list:
    """Một số (dùng chung) hoặc list dài n_banks (theo bank_id 0..K-1) -> list dài n_banks."""
    if isinstance(value, (list, tuple)):
        if len(value) != n_banks:
            raise ValueError(f"Cần list dài {n_banks} (theo bank_id), nhận {len(value)}: {value}")
        return [float(v) for v in value]
    return [float(value)] * n_banks


def validate(cfg: dict) -> None:
    """Kiểm tra tổ hợp khoá DP theo dp_mode; báo lỗi thay vì lặng lẽ bỏ qua."""
    mode = cfg["dp_mode"]
    q = cfg.get("sample_rate")
    if q is not None and (mode == "off" or not 0 < q <= 1):
        raise ValueError(f"sample_rate={q} cần dp_mode khác off và nằm trong (0, 1]")
    if mode == "off":
        given = [k for k in DP_KEYS if cfg[k] is not None]
        if given:
            raise ValueError(f"dp_mode=off nhưng có {given}; đặt null hoặc chọn dp_mode khác")
        return
    if cfg["strategy"] != "fedavg":
        # Opacus chỉ cắt/cộng nhiễu gradient từng mẫu; số hạng proximal sẽ bị bỏ mất lặng lẽ
        raise NotImplementedError("DP mới cài cho strategy=fedavg")
    if not (cfg["max_grad_norm"] and cfg["max_grad_norm"] > 0):
        raise ValueError(f"dp_mode={mode} cần max_grad_norm > 0")
    if mode == "clip_only":
        extra = [k for k in ("target_epsilon", "noise_multiplier", "delta") if cfg[k] is not None]
        if extra:
            raise ValueError(f"dp_mode=clip_only (epsilon = inf) không dùng {extra}")
        return
    if cfg["delta"] is None or not 0 < cfg["delta"] < 1:
        raise ValueError("dp_mode=dp cần 0 < delta < 1")
    if (cfg["target_epsilon"] is None) == (cfg["noise_multiplier"] is None):
        raise ValueError("dp_mode=dp cần đúng một trong target_epsilon, noise_multiplier")
    key = "target_epsilon" if cfg["noise_multiplier"] is None else "noise_multiplier"
    vals = per_bank(cfg[key], cfg["n_banks"])
    if any(not math.isfinite(v) or v <= 0 for v in vals):
        raise ValueError(f"{key} phải > 0 và hữu hạn: {cfg[key]}")


def sample_rate(batch_size: int, n: int) -> float:
    q = batch_size / n
    if not 0 < q <= 1:
        raise ValueError(f"sample_rate = {batch_size}/{n} ngoài (0, 1]")
    return q


def steps_per_epoch(q: float) -> int:
    return max(1, round(1 / q))


def total_steps(cfg: dict, q: float) -> int:
    return cfg["rounds"] * cfg["local_epochs"] * steps_per_epoch(q)


def plan(cfg: dict, n_train: dict) -> dict:
    """{bank: kế hoạch} cho các ngân hàng tham gia (dp_mode != off), tính TRƯỚC khi train.

    n_train: {bank_id: số mẫu train}. Kế hoạch gồm q, số bước mỗi epoch, tổng số bước T,
    target_epsilon, sigma (noise multiplier) và C."""
    mode = cfg["dp_mode"]
    targets = (per_bank(cfg["target_epsilon"], cfg["n_banks"]) if cfg["target_epsilon"] is not None
               else [math.nan] * cfg["n_banks"])
    fixed = (per_bank(cfg["noise_multiplier"], cfg["n_banks"]) if cfg["noise_multiplier"] is not None
             else None)
    out = {}
    for b, n in n_train.items():
        fixed_q = cfg.get("sample_rate")
        q = sample_rate(cfg["batch_size"], n) if fixed_q is None else float(fixed_q)
        T = total_steps(cfg, q)
        if mode == "dp":
            assert cfg["delta"] < 1 / n, f"ngân hàng {b}: delta={cfg['delta']} >= 1/n_i = {1 / n}"
            sigma = fixed[b] if fixed else get_noise_multiplier(
                target_epsilon=targets[b], target_delta=cfg["delta"], sample_rate=q, steps=T,
                accountant="rdp")
        else:  # clip_only
            sigma = 0.0
        out[b] = {"n": n, "q": q, "steps_per_epoch": steps_per_epoch(q), "steps": T,
                  "target_epsilon": targets[b], "sigma": float(sigma), "C": cfg["max_grad_norm"],
                  "batch": cfg["batch_size"] if fixed_q is None else max(1, round(q * n))}
    return out


def account(acc: RDPAccountant, sigma: float, q: float, steps: int) -> None:
    """Ghi `steps` bước DP-SGD vào accountant (cộng dồn, không reset)."""
    for _ in range(steps):
        acc.step(noise_multiplier=sigma, sample_rate=q)


def epsilon(acc: RDPAccountant, delta: float) -> float:
    return float(acc.get_epsilon(delta)) if acc.history else 0.0


def recompute(history, delta: float, accountant: str = "rdp") -> float:
    """Tính lại epsilon độc lập từ history = [(sigma, q, số bước), ...] bằng accountant mới."""
    from opacus.accountants import create_accountant
    acc = create_accountant(accountant)
    acc.history = list(history)
    return float(acc.get_epsilon(delta))
