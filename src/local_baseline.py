"""Mốc MLP local-only: file kết quả của từng bản, dùng chung cho mọi báo cáo.

Bản chính (từ 23/12/2026) = "ep100": đủ 100 epoch, lấy epoch cuối, không dừng sớm, không dùng val
(configs/e1_local_ep100.yaml, configs/e1_sparkov_local_ep100.yaml), giống FedAvg 100 vòng x 1 epoch.
  ep300      độ nhạy, 300 epoch, chỉ min20: cho các so sánh với FedAvg 300 vòng (E3, E6, Sparkov).
  earlystop  bản cũ, dừng sớm theo AUPRC val (patience 5; trần 30 ở ULB, 100 ở Sparkov): phụ lục.
             Ở ULB, 5/50 ô min20 (alpha 1 và 0.1) dừng ở epoch 6 với epoch tốt nhất = 1, AUPRC 0.001–0.015.
  ep100_adamreset  chỉ ULB min20, CHẨN ĐOÁN: như ep100 nhưng Adam mới mỗi epoch (như FedAvg); không phải mốc.
  earlystop_cap30  chỉ Sparkov: dừng sớm, trần 30 (phụ lục cũ của DATASET2_REPORT).
  best       "local chọn theo validation", chỉ min20: mỗi (alpha, seed, ngân hàng) chọn MLP ep100 hoặc XGBoost
             local theo AUPRC VAL của chính ngân hàng (scripts/local_best.py). Cột model = mô hình được chọn.
             XGBoost đã dùng chính val đó để dừng sớm, nên lựa chọn nghiêng về XGBoost. Tên cũ "local tốt
             nhất" đã bỏ: ở ULB mốc này KÉM XGBoost local ở alpha 100 và 1 (0,775 < 0,779; 0,743 < 0,754).
             Mã "best"/"local_best" trong tên file, cột và run_id giữ nguyên để run_id không đổi.
Xem LIMITATIONS.md về việc quy tắc ep100 được chọn sau khi đã thấy lỗi dừng sớm và số E5.

e5_single (chỉ ULB min20) là v({i}) của E5: FedAvg 100 vòng chỉ với ngân hàng i (results/e5_coalitions.csv),
không phải một file local; đọc bằng e5_single().
"""
import pandas as pd

from data import ROOT

RES = ROOT / "results"
MAIN = "ep100"
FILES = {
    "ulb": {"ep100": "e1_local_ep100_runs.csv", "ep300": "e1_local_ep300_runs.csv",
            "earlystop": "e1_runs.csv", "ep100_adamreset": "e1_local_ep100_adamreset_runs.csv",
            "best": "e1_local_best_runs.csv"},
    "sparkov": {"ep100": "e1_sparkov_local_ep100_runs.csv", "ep300": "e1_sparkov_local_ep300_runs.csv",
                "earlystop": "e1_sparkov_ep100_runs.csv", "earlystop_cap30": "e1_sparkov_runs.csv",
                "best": "e1_sparkov_local_best_runs.csv"},
}
LABEL = {"ep100": "MLP local 100 epoch (chính)", "ep300": "MLP local 300 epoch (độ nhạy)",
         "earlystop": "MLP local dừng sớm (phụ lục)", "earlystop_cap30": "MLP local dừng sớm, trần 30",
         "ep100_adamreset": "MLP local 100 epoch, reset Adam mỗi epoch (chẩn đoán)",
         "best": "local chọn theo validation (MLP ep100 hoặc XGBoost)",
         "e5_single": "v({i}) của E5 (FedAvg 1 ngân hàng, 100 vòng)"}
DIAGNOSTIC = {"ep100_adamreset", "earlystop_cap30"}  # không dùng làm mốc so sánh trong các bảng FL − local


def path(dataset: str = "ulb", version: str = MAIN, res=RES):
    try:
        return res / FILES[dataset][version]
    except KeyError:
        raise ValueError(f"không có bản MLP local {version!r} cho dataset {dataset!r}") from None


def available(dataset: str = "ulb", res=RES) -> list[str]:
    """Các bản có file kết quả, bản chính đứng đầu."""
    return [v for v in FILES[dataset] if path(dataset, v, res).exists()]


def runs(dataset: str = "ulb", version: str = MAIN, variant: str | None = None, res=RES) -> pd.DataFrame:
    """Dòng local/mlp (schema RUN_COLUMNS) của một bản; mỗi (alpha, variant, seed, bank) đúng một dòng."""
    p = path(dataset, version, res)
    if not p.exists():
        raise FileNotFoundError(f"chưa có {p.name}: chạy run_e1.py với config tương ứng ({version})")
    r = pd.read_csv(p)
    # bản "best" có model = mô hình được chọn (mlp hoặc xgboost); các bản khác chỉ lấy dòng MLP
    r = r[(r.setting == "local") & ((r.model == "mlp") | (version == "best"))]
    if variant is not None:
        r = r[r.variant == variant]
    if r.duplicated(["alpha", "variant", "seed", "bank"]).any():
        raise ValueError(f"{p.name}: trùng (alpha, variant, seed, bank)")
    return r.copy()


def per_bank(dataset: str = "ulb", version: str = MAIN, res=RES) -> pd.DataFrame:
    """File theo ngân hàng (BANK_COLUMNS) của một bản: AUPRC trên test RIÊNG của ngân hàng."""
    p = path(dataset, version, res)
    return pd.read_csv(p.with_name(p.name.replace("_runs.csv", "_per_bank.csv")))


def e5_single(res=RES) -> pd.DataFrame:
    """v({i}) của E5 (ULB min20): (alpha, variant, seed, bank, auprc), auprc = final_round_auprc của liên minh
    chỉ có ngân hàng i, trên test toàn cục. Không có AUPRC trên test riêng."""
    p = res / "e5_coalitions.csv"
    if not p.exists():
        raise FileNotFoundError(f"chưa có {p.name} (kết quả E5)")
    c = pd.read_csv(p, dtype={"banks": str}, keep_default_na=False)
    c = c[(c.banks.str.len() > 0) & ~c.banks.str.contains("|", regex=False)]
    out = pd.DataFrame({"alpha": c.alpha.astype(float), "variant": c.variant, "seed": c.seed.astype(int),
                        "bank": c.banks.astype(int), "auprc": pd.to_numeric(c.final_round_auprc)})
    if out.duplicated(["alpha", "variant", "seed", "bank"]).any():
        raise ValueError("e5_coalitions.csv: trùng liên minh một ngân hàng")
    return out.reset_index(drop=True)


def replace_local_mlp(e1: pd.DataFrame, dataset: str = "ulb", version: str = MAIN, res=RES) -> pd.DataFrame:
    """Thay các dòng local/mlp của một bảng E1 bằng bản `version` (mặc định bản chính)."""
    is_loc = (e1.setting == "local") & (e1.model == "mlp")
    new = runs(dataset, version, res=res)
    new = new[new.variant.isin(e1.loc[is_loc, "variant"].unique())]
    return pd.concat([e1[~is_loc], new], ignore_index=True)
