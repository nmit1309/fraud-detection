"""Ghi docs/MANUSCRIPT_FIXES.md: chỗ nào trong bản Word 23/12/2026 còn số cũ, và số mới là gì. Chỉ đọc results/, không train.

    $env:PYTHONIOENCODING = "utf-8"
    python scripts/manuscript_fixes.py

Số mới tính từ CSV; số cũ chép nguyên cụm chữ trong bản Word để tìm được bằng Ctrl+F. Kết quả vòng lặp tham gia lấy từ
results/e6_loop_summary.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_tables as et  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "docs" / "MANUSCRIPT_FIXES.md"
A = [100.0, 1.0, 0.1]

# Hình, bảng trong paper/floats: (mục, cụm chữ trong bản Word, viết thêm sau cụm đó, ghi chú). Hình, bảng của E5, E6 đã được nhắc trong phần chữ.
MENTIONS = [
    ("3.1", "α = 1 và α = 0,1 cho độ lệch nhãn tăng dần", r"(Hình~\ref{fig:partition_share})"),
    ("3.1", "Phép chia thay đổi nhiều theo hạt giống", r"(Hình~\ref{fig:partition_label_min20} ở phụ lục là hạt giống 0)"),
    ("3.1", "với pure có hạt giống mà tới 3 ngân hàng không có ca gian lận nào",
     r"(Hình~\ref{fig:partition_share_pure} và~\ref{fig:partition_label_pure} ở phụ lục)"),
    ("6.1", "FedAvg và mô hình tập trung không phân biệt được", r"(Bảng~\ref{tab:e1_auprc}; Hình~\ref{fig:e1_auprc} ở phụ lục)"),
    ("6.2", "FedProx với μ = 0,01 chọn trên AUPRC validation gộp", r"(Bảng~\ref{tab:e2_mu} ở phụ lục)"),
    ("6.2", "(1) FL có ích ở mọi mức non-IID", r"(Bảng~\ref{tab:e2_gain} ở phụ lục)", "Đặt vào câu mới ở phần 2"),
    ("6.2", "Khi α giảm, chất lượng FedAvg giảm", r"(Hình~\ref{fig:e2_convergence} ở phụ lục)"),
    ("6.3", "ngân hàng ít gian lận được lợi nhiều nhất", r"(Hình~\ref{fig:e2_bank_gain})"),
    ("6.4", "Ở α = 1, ε = 8, 4, 2 giữ được 0,72, 0,70, 0,68", r"(Bảng~\ref{tab:e3_dp}, Hình~\ref{fig:e3_eps_auprc})"),
    ("6.4", "chưa chứng minh được FL có DP tốt hơn mỗi ngân hàng tự train", r"(Bảng~\ref{tab:e3_xgb} ở phụ lục cho mốc XGBoost)"),
    ("6.4", "Với cùng ε, ngân hàng nhỏ cần σ lớn gấp khoảng 5–11 lần ngân hàng lớn", r"(Hình~\ref{fig:e3_sigma} ở phụ lục)"),
    ("7.5", "AUC từ 0,498 đến 0,501 ở mọi mức", r"(Bảng~\ref{tab:e4_mia} ở phụ lục)"),
    ("7.5", "AUC trên mẫu gian lận là 0,54 (α = 1) và 0,57 (α = 0,1)", r"(Hình~\ref{fig:e4_mia})"),
    ("7.5", "Không có dòng nào trong 1 200 dòng DP vi phạm cận", r"(Hình~\ref{fig:e4_roc_fraud} ở phụ lục)"),
    ("7.5", "đi từ không DP sang ε = 8 mất 0,05 AUPRC", r"(Hình~\ref{fig:e4_tradeoff} ở phụ lục)"),
    ("7.6", "Bảng 7 cho AUPRC trên test toàn cục", r"Bảng~\ref{tab:sparkov_auprc}", 'Thay cho chữ "Bảng 7"'),
    ("7.6", "Hiệu FedAvg − MLP local (trung bình 5 ngân hàng", r"(Bảng~\ref{tab:sparkov_gain} ở phụ lục)"),
    ("7.6", "hiệu trung bình âm với CI dưới 0 ở mọi ε của cả hai α", r"(Hình~\ref{fig:sparkov_eps_auprc}; Bảng~\ref{tab:sparkov_dp} ở phụ lục)"),
    ("7.6", "không phát hiện được khác biệt có ý nghĩa thống kê; chi phí nhiễu", r"(Hình~\ref{fig:sparkov_clip} ở phụ lục)", 'Đặt ngay sau chữ "thống kê"'),
]

# Ghi chú nội bộ trong bản Word: (mục, cụm chữ, cách xử lý)
NOTES = [
    ("4", "Cấu hình được chọn trong lần chạy thử ngày 13/12", 'Viết "trong một lần chạy thử trước đó", giữ phần còn lại'),
    ("6", "Quy ước chính thức (đã chốt với Vóc, 18/12)", "Đưa nội dung vào mục Thiết lập, bỏ tên, ngày và câu về bản 13/12"),
    ("6.1", "Cảnh báo khi viết bài.", "Bỏ, ý này đã có ở mục Hạn chế (tinh chỉnh không đối xứng)"),
    ("6.4", "Số hiệu so với local lấy từ report E3", "Bỏ cả đoạn, bảng đã có hiệu và CI"),
    ("7.2", "Ghi chú cho 28/12", "Bỏ cùng cả mục 7.2 (danh sách bảng và hình)"),
    ("7.4.1", "Còn chờ Hùng: hình e6_free_rider", "Bỏ, hình đã xong"),
    ("7.5", "Cách viết trong bài (theo khuyến nghị của Vóc)", "Bỏ phần mở đầu, giữ kết luận và câu giải thích vì sao AUC ≈ 0,5 khi mô hình hỏng"),
    ("9", "Còn thiếu so với kế hoạch", "Bỏ, đã có ở dòng \"Hai bộ dữ liệu\""),
]


def n(x, d=3, sign=False):
    return et.raw(x, d, sign).replace("-", "−")


def ci(lo, hi, sign=False):
    return f"[{n(lo, sign=sign)}; {n(hi, sign=sign)}]"


def pm(x):
    return f"{n(x.mean())} ± {n(x.std())}"


def listing(values):
    """a; b và c (chấm phẩy vì số dùng dấu phẩy thập phân)."""
    v = list(map(str, values))
    return "; ".join(v[:-1]) + " và " + v[-1]


def load():
    """Mọi số dùng trong danh sách."""
    d = {}
    f = pd.read_csv(RES / "fl_vs_local.csv").set_index(["dataset", "fl", "comparator", "alpha"])
    d["fvl"] = lambda ds, fl, comp, a: f.loc[(ds, fl, comp, a)]
    d["local"] = {ds: et.seed_mean(et.fvl.comparators(ds)["mlp_ep100"][0]) for ds in ("ulb", "sparkov")}
    r = et.e1_runs()["ulb"]
    d["central"] = et.seed_mean(r[(r.variant == "min20") & (r.setting == "central") & (r.model == "mlp")])
    d["e3x"] = et.vs_local("e3_v2", "_xgb_local")
    for p in ("e3_v2", "e3_sparkov"):
        v = pd.read_csv(RES / f"{p}_vs_local.csv")
        d[p] = v.assign(mode=v["mode"].astype(str), half=(v.ci_high - v.ci_low) / 2).set_index(["alpha", "mode"]).sort_index()
    s = pd.read_csv(RES / "e3_v2_summary.csv", encoding="utf-8-sig")
    d["e3"] = s.assign(mode=s["mode"].astype(str)).set_index(["alpha", "mode"])
    g = pd.read_csv(RES / "e2_bank_gain.csv").query("variant == 'min20'")
    d["neg"] = g[g.gain_global <= 0].sort_values("n_fraud_train")
    d["rho"] = {(a, c): np.mean([spearmanr(x.gain_global, x[c])[0] for _, x in y.groupby("seed")])
                for a, y in g.groupby("alpha") for c in ("n_fraud_train", "n_train")}
    d["best"] = pd.read_csv(RES / "e6_best_choice.csv").set_index(["alpha", "k", "cost_form"]).n_join
    d["k0"] = pd.read_csv(RES / "e6_k0_by_eps.csv").set_index("alpha")
    d["fr"] = pd.read_csv(RES / "e6_free_rider_groups.csv").set_index(["group", "alpha"])
    d["frj"] = pd.read_csv(RES / "e6_free_rider.csv").query("cost_form == 'linear' and k == 0.1").set_index(["group", "alpha"])
    d["sens"] = pd.read_csv(RES / "e6_baseline_sensitivity.csv").set_index(["baseline", "alpha"])
    d["dec"] = pd.read_csv(RES / "e5_decomposition.csv").set_index("alpha").term_first_share
    d["rho5"] = pd.read_csv(RES / "e5_gain_correlation.csv").query("baseline == 'ep100'").set_index("alpha").rho_shapley_gain
    d["mc"] = pd.read_csv(RES / "e5_appendix_montecarlo.csv").groupby("m").rel_err_vs_mean_phi.mean()
    d["single"] = pd.read_csv(RES / "local_mlp_vs_e5.csv").set_index("alpha").diff_mean
    p = pd.read_csv(RES / "e6_choice_pairs.csv")
    d["choice"] = p[p.participate & (p.k >= 0.1)].assign(dp=lambda x: np.isfinite(x.eps))
    return d


def build() -> str:
    d = load()
    fvl, e3, vs, sp = d["fvl"], d["e3"], d["e3_v2"], d["e3_sparkov"]
    loc = {ds: {a: pm(d["local"][ds][a]) for a in A} for ds in d["local"]}
    avg = {ds: {a: n(d["local"][ds][a].mean()) for a in A} for ds in d["local"]}
    f100 = {a: fvl("ulb", "fedavg_100", "mlp_ep100", a) for a in A}
    prox = {a: fvl("ulb", "fedprox_100", "mlp_ep100", a) for a in A}
    xgb = {a: fvl("ulb", "fedavg_100", "xgboost", a) for a in A}
    s300 = {a: fvl("sparkov", "fedavg_300", "mlp_ep100", a) for a in A}
    s100 = {a: fvl("sparkov", "fedavg_100", "mlp_ep100", a) for a in A}
    sx = {a: fvl("sparkov", "fedavg_300", "xgboost", a) for a in A}
    diff = {a: n(f100[a]["diff"], sign=True) for a in A}
    short = lambda x: n(x["diff"], 2, True)  # noqa: E731
    pairs = lambda x: f"{int(x.n_gain_global_pos)}/{int(x.n_pairs)}"  # noqa: E731
    dp = lambda a, m: n(vs.loc[(a, m)].diff_mean, sign=True)  # noqa: E731
    neg = {a: x for a, x in d["neg"].groupby("alpha")}
    fr, ur, frj = d["fr"].loc["free_rider"], d["fr"].loc["under_rewarded"], d["frj"]
    joined = lambda g, a: f"{int(frj.loc[(g, a)].n_join_best)}/{int(frj.loc[(g, a)].n_pairs)}"  # noqa: E731
    k0, best = d["k0"], d["best"]
    size = sorted(set(fr.n_pairs) | set(ur.n_pairs))
    lin = d["choice"][d["choice"].cost_form == "linear"]
    oth = d["choice"][d["choice"].cost_form != "linear"]
    late = best[best.index.get_level_values("k") >= 0.2]
    # các câu khẳng định trong danh sách, kiểm tra trước khi viết
    assert f100[100.0].ci_low > 0 and f100[1.0].ci_low > 0 > f100[0.1].ci_low
    assert all(prox[a].ci_low > 0 for a in A) and all(xgb[a].p_holm > 0.05 for a in A)
    assert all(vs.loc[(a, m)].ci_low < 0 for a in (1.0, 0.1) for m in ("8", "4", "2", "1", "0.5"))
    assert all(vs.loc[(a, m)].ci_high < 0 for a in (1.0, 0.1) for m in ("2", "1", "0.5"))
    e = pd.read_csv(RES / "e3_v2_vs_local_ep300.csv")
    e = e.assign(mode=e["mode"].astype(str)).set_index(["alpha", "mode"]).ci_high
    assert [(a, m) for a in (1.0, 0.1) for m in ("2", "1", "0.5") if e[(a, m)] > 0] == [(1.0, "2")]
    assert all(sp.loc[(a, m)].ci_high < 0 for a in (1.0, 0.1) for m in ("8", "4", "2", "1"))
    assert [m for m in ("8", "4", "2", "1", "0.5") for a in (1.0, 0.1) if vs.loc[(a, m)].diff_mean > 0] == ["8"]
    assert s300[100.0].ci_low > 0 and s300[1.0].ci_low > 0 > s300[0.1].ci_low
    ex = d["e3x"]
    eps = ("8", "4", "2", "1", "0.5")
    assert all(ex.loc[(a, m)].diff_mean < 0 for a in (1.0, 0.1) for m in eps)
    assert all((ex.loc[(a, m)].p_holm < 0.05) == (m in ("2", "1", "0.5")) for a in (1.0, 0.1) for m in ("off_same_cfg", "clip_only") + eps)
    assert k0["0.5"].eq(0).all() and all(joined("under_rewarded", a).startswith("0/") for a in (1.0, 0.1))

    half = lambda a, ms: [vs.loc[(a, m)].half for m in ms]  # noqa: E731
    h1, h01 = half(1.0, ["8", "4", "2"]), half(0.1, ["8", "4", "2", "1"])
    loop = pd.read_csv(RES / "e6_loop_summary.csv").query("baseline == 'ep100' and order == 'simultaneous' and theta == 0")
    nodp = loop[loop.part == "nodp"].set_index(["alpha", "k"])
    assert all(nodp.loc[(a, 0.1)].n_final == 0 for a in A)
    dpl = loop[(loop.part == "dp") & (loop.k == 0)]                      # vòng lặp có DP (300 vòng FL), chưa tính chi phí
    assert dpl[(dpl.alpha == 0.1) & np.isfinite(dpl.eps)].n_dissolved.eq(5).all()
    left = dpl[dpl.alpha == 1].groupby("eps").n_final.max()

    out = [f"""# Sửa số trong bản Word (bản 23/12/2026)

> Sinh tự động bằng `python scripts/manuscript_fixes.py` từ `results/`, không sửa tay. Cột "Cũ" chép nguyên cụm chữ trong bản Word để tìm bằng Ctrl+F.

**Vì sao số đổi.** Ngày 23/12 mốc tự train đổi từ MLP dừng sớm sang MLP 100 epoch cố định, vì 5 lần train cũ bị hỏng (AUPRC gần 0). Mọi số *so với tự train* đổi theo. Số của FedAvg, FedProx, DP, E4 và bảng giá trị liên minh của E5 **không đổi**.

**Bốn thay đổi lớn nhất**

1. FedAvg hơn tự train khoảng 0,06 AUPRC, không phải 0,10–0,19. Ở α = 0,1 chưa có ý nghĩa thống kê.
2. FL có DP: chỉ ô α = 1, ε = 8 còn ngang tự train. Không mức ε nào cho thấy lợi ích có ý nghĩa thống kê, và ở ε ≤ 2 thì thấp hơn tự train.
3. Mục 7.4 và 7.4.1 đổi gần hết số, nên thay cả mục. Có thêm kết quả mới: ngân hàng rời đi thì liên minh train lại, và liên minh tan rã từ k = 0,1. Có DP thì ở α = 0,1 liên minh tan rã ngay cả khi k = 0.
4. Hai bộ dữ liệu giờ dùng chung một mốc tự train, nên bỏ các đoạn nói hai bên khác số epoch.

**Độ dài.** Ghép thử chữ của bản 23/12 với hình và bảng mới thì thân bài dài khoảng 11 trang, chưa có tóm tắt và kết luận. Thêm hai phần đó thì khoảng 11,5–11,8 trang, giới hạn là 12. Vì vậy phần chữ không nên dài hơn bản 23/12.

## 1. Thay cả mục

| Trong bản Word | Thay bằng | Ghi chú |
|---|---|---|
| 7.3 (E5) | `paper/sections/06e-e5.tex` | Kiểm tra cài đặt và Monte Carlo chuyển xuống phụ lục |
| 7.4 (E6): định nghĩa U, c(ε; k), ba dạng chi phí | `paper/sections/05b-dong-luc.tex` | Mục Method mới, "Động lực tham gia" |
| 7.4 (E6): kết quả | `paper/sections/06f-e6.tex` | Có thêm vòng lặp tham gia |
| 7.4.1 (free-rider) | `paper/sections/06g-free-rider.tex` | |
| Mọi bảng số trong mục 6 và 7 | `paper/tables/` | Bảng 2 và 3 gộp làm một. Chỉ cần gọi `\\ref`, xem phần 5 |
| Mọi hình | `paper/figures/` | Hình 12 (free-rider) đã chuẩn hóa style |

## 2. Sửa từng chỗ
"""]

    def table(title, rows):
        out.append(f"### {title}\n\n| Cũ | Mới | Nguồn |\n|---|---|---|")
        out.extend(f"| {' | '.join(r)} |" for r in rows)
        out.append("")

    FVL, E3V, SPV, BG = "`fl_vs_local.csv`", "`e3_v2_vs_local.csv`", "`e3_sparkov_vs_local.csv`", "`e2_bank_gain.csv`"
    three = lambda d_, sign=False: listing([n(d_[a]["diff"], sign=sign) for a in A])  # noqa: E731
    mean3 = three(f100)
    table("Mục 2: Introduction", [
        ("hơn mô hình cục bộ từ 0,10 đến 0,19 AUPRC khi α giảm từ 100 xuống 0,1",
         f"hơn mô hình tự train khoảng 0,06 AUPRC ở cả ba mức α ({mean3}); ở α = 0,1 chưa có ý nghĩa thống kê, CI 95 % {ci(f100[0.1].ci_low, f100[0.1].ci_high)}", FVL),
        ("0,806 ± 0,016 so với 0,795 ± 0,028",
         f"Số đúng, nhưng 0,795 là trung bình gộp cả ba α. Riêng α = 100 là {pm(d['central'][100.0])} (Bảng 1). Chọn một và ghi rõ", "`e1_central_pooled.csv`"),
        ("(+0,28 và +0,25 AUPRC với FedAvg 300 vòng", f"({short(s300[100.0])} và {short(s300[1.0])} AUPRC với FedAvg 300 vòng", FVL),
        ("FedAvg hơn mô hình cục bộ 0,10–0,19 AUPRC ở cả ba mức", "FedAvg hơn mô hình tự train khoảng 0,06 AUPRC, có ý nghĩa thống kê ở α = 100 và 1", FVL),
        ("(FedAvg 300 vòng: +0,28 và +0,25 AUPRC)", f"(FedAvg 300 vòng: {short(s300[100.0])} và {short(s300[1.0])} AUPRC)", FVL),
        ("ngân hàng đóng góp nhiều nhưng được lợi ít là nhóm ít muốn ở lại nhất",
         f"Vẫn đúng ({joined('under_rewarded', 1.0)} và {joined('under_rewarded', 0.1)} cặp ở lại khi k = 0,1), nhưng phần lớn do cách chia nhóm. Nên thay bằng kết quả vòng lặp: từ k = 0,1 liên minh tan rã ở cả ba mức α (không DP); có DP thì ở α = 0,1 tan rã ngay cả khi k = 0",
         "`e6_free_rider.csv`, `e6_loop_summary.csv`"),
    ])
    table("Mục 3 và 4: ký hiệu", [
        ("với mỗi lớp k, tỉ lệ p_k", "Đổi chỉ số lớp sang y (p_y), vì k là mức chi phí riêng tư ở E6", "`05b-dong-luc.tex`"),
        ("trung bình của K bản cập nhật; với K = 5", "N bản cập nhật; với N = 5. Tương tự, trọng số 1/K (mục 4 và 6.3) thành 1/N", "Mục 3.1 đã dùng N = 5"),
        ("được định nghĩa ở mục 7.4", r"được định nghĩa ở mục Động lực tham gia (`\ref{sec:incentive}`)", "`05b-dong-luc.tex`"),
    ])
    table("Mục 6.1 và 6.2: E1, E2", [
        ("0,701 ± 0,022", f"{loc['ulb'][100.0]} (tự train, α = 100)", "`e1_local_ep100_runs.csv`"),
        ("0,674 ± 0,066", f"{loc['ulb'][1.0]} (tự train, α = 1)", "như trên"),
        ("0,547 ± 0,088", f"{loc['ulb'][0.1]} (tự train, α = 0,1)", "như trên"),
        ("FedAvg hơn mô hình cục bộ khoảng 0,105 AUPRC", f"FedAvg hơn mô hình tự train {n(f100[100.0]['diff'])} AUPRC, CI 95 % {ci(f100[100.0].ci_low, f100[100.0].ci_high)}", FVL),
        ("(1) FL có ích ở mọi mức non-IID: FedAvg hơn mô hình cục bộ từ 0,10 đến 0,19 AUPRC",
         f"(1) FedAvg hơn mô hình tự train {mean3} AUPRC ở α = 100, 1 và 0,1; ở α = 0,1 không phát hiện được lợi ích có ý nghĩa thống kê (CI 95 % {ci(f100[0.1].ci_low, f100[0.1].ci_high)}). FedProx hơn tự train {three(prox)}, CI trên 0 ở cả ba mức", FVL),
        ("25/25, 24/25 và 21/25 cặp", f"{pairs(f100[100.0])}, {pairs(f100[1.0])} và {pairs(f100[0.1])} cặp", FVL),
        ("*(nên thêm)*", f"So với XGBoost tự train, FedAvg hơn {three(xgb)}, chưa có ý nghĩa thống kê sau hiệu chỉnh Holm (CI, p và p Holm ở bảng phụ lục `e2_gain`). Người phản biện dễ hỏi câu này", FVL),
    ])
    lost = {a: listing(neg[a].n_fraud_train) for a in neg}
    table("Mục 6.3: ngân hàng nào không được lợi", [
        ("các điểm âm của gain_global hầu hết nằm ở α = 0,1 và thuộc ngân hàng có nhiều gian lận (177–207 ca)",
         f"có {len(d['neg'])} điểm âm trên 75: {len(neg[0.1])} ở α = 0,1 (ngân hàng có {lost[0.1]} ca gian lận) và {len(neg[1.0])} ở α = 1 ({lost[1.0]} ca); thấp nhất là {n(d['neg'].gain_global.min())}", BG),
    ])
    old = {(1.0, "off_same_cfg"): "+0,092", (1.0, "clip_only"): "+0,083", (1.0, "8"): "+0,045", (1.0, "4"): "+0,028", (1.0, "2"): "+0,009",
           (1.0, "1"): "−0,138", (1.0, "0.5"): "−0,582", (0.1, "off_same_cfg"): "+0,194", (0.1, "clip_only"): "+0,175", (0.1, "8"): "+0,047",
           (0.1, "4"): "−0,032", (0.1, "2"): "−0,330", (0.1, "1"): "−0,429", (0.1, "0.5"): "−0,546"}
    name = lambda m: {"off_same_cfg": "không DP (300 vòng)", "clip_only": "chỉ cắt"}.get(m, "ε = " + m.replace(".", ","))  # noqa: E731
    out.append("### Mục 6.4: E3, cột \"Hiệu so với local\"\n\nCột AUPRC, ngân hàng tệ nhất và số lần sụp giữ nguyên. Nguồn: `e3_v2_vs_local.csv`.\n\n"
               "| Mức riêng tư | α = 1: cũ | mới | CI 95 % mới | α = 0,1: cũ | mới | CI 95 % mới |\n|---|---|---|---|---|---|---|")
    for m in et.MODES:
        out.append(f"| {name(m)} | " + " | ".join(f"{old[a, m]} | {dp(a, m)} | {ci(vs.loc[(a, m)].ci_low, vs.loc[(a, m)].ci_high, True)}" for a in (1.0, 0.1)) + " |")
    out.append("")
    x8 = {a: vs.loc[(a, "8")] for a in (1.0, 0.1)}
    table("Mục 6.4: phần chữ", [
        ("Ở α = 1 với ε ≥ 2 và ở α = 0,1 với ε = 8, trung bình FedAvg + DP cao hơn MLP local",
         f"Chỉ ở α = 1 với ε = 8, trung bình FedAvg có DP còn cao hơn MLP tự train ({dp(1.0, '8')}). Ở ε ≤ 2, CI 95 % nằm hẳn dưới 0 ở cả hai mức α (riêng α = 1, ε = 2 thì CI chứa 0 nếu lấy mốc 300 epoch)", f"{E3V}, `e3_v2_vs_local_ep300.csv`"),
        ("nhiều nhất chỉ 15/25 cặp (ngân hàng, hạt giống) được lợi, so với 20–24/25 khi không DP",
         f"nhiều nhất chỉ {pairs(x8[1.0])} cặp (α = 1, ε = 8) và {pairs(x8[0.1])} cặp (α = 0,1, ε = 8) được lợi, so với {pairs(vs.loc[(1.0, 'off_same_cfg')])} ở mỗi mức khi không DP (300 vòng)", E3V),
        ("CI rộng khoảng ±0,09 (α = 1) và ±0,15–0,25 (α = 0,1), nên cần nhiều hạt giống hơn để phân biệt mức chênh 0,03–0,05",
         f"CI rộng khoảng ±{n(max(h1), 2)} ở α = 1 (ε ≥ 2) nhưng ±{n(min(h01), 2)} đến ±{n(max(h01), 2)} ở α = 0,1 (ε ≥ 1), nên ở α = 0,1 cần nhiều hạt giống hơn", E3V),
        ("*(nên thêm)*", "So với XGBoost tự train, FedAvg có DP thấp hơn ở mọi ε hữu hạn: "
         + "; ".join(f"α = {n(a, 0 if a == 1 else 1)}: {listing([n(ex.loc[(a, m)].diff_mean, sign=True) for m in ('8', '4', '2')])}" for a in (1.0, 0.1))
         + " ở ε = 8, 4 và 2. Sau hiệu chỉnh Holm, khác biệt có ý nghĩa thống kê từ ε ≤ 2. CI và p ở bảng phụ lục `e3_xgb`", "`e3_v2_vs_local_xgb_local.csv`"),
    ])
    table("Mục 7.1 và 7.2: hai bảng danh sách", [
        ("U = gain_global(ε) − c(ε; k), không train", "U = gain_global(ε) − c(ε; k). Quyết định tĩnh không train thêm; vòng lặp tham gia train lại các liên minh nhỏ hơn", "`docs/E6_LOOP_REPORT.md`"),
        ("Chờ Hùng chuẩn hóa style", "Xong", "`paper/figures/e6_free_rider.pdf`"),
    ])
    out.append("### Mục 7.4: E6\n\nNếu vẫn giữ bản Word thì thay bảng tham gia bằng bảng này (số cặp trên 25: tuyến tính / log / bão hòa). Nguồn: `e6_best_choice.csv`.\n\n| α | " +
               " | ".join(f"k = {et.short(k).strip('$')}" for k in (0, 0.02, 0.05, 0.1, 0.2, 0.4)) + " |\n|" + "---|" * 7)
    for a in (1.0, 0.1):
        out.append(f"| {n(a, 0 if a == 1 else 1)} | " + " | ".join(" / ".join(str(best[a, k, c]) for c, _ in et.FORMS) for k in (0, 0.02, 0.05, 0.1, 0.2, 0.4)) + " |")
    out.append("")
    table("Mục 7.3 và 7.4: phần chữ", [
        ("chiếm 88–90 % tổng Shapley", f"chiếm {n(100 * d['dec'].min(), 1)}–{n(100 * d['dec'].max(), 1)} % tổng Shapley", "`e5_decomposition.csv`"),
        ("là −0,42 ở α = 1: ngân hàng đóng góp nhiều thường được lợi ít",
         f"là {n(d['rho5'][1.0], 2)} ở α = 1, nhưng phần lớn do cách tính (cả hai đều dựa trên khả năng tự train), nên không dùng làm bằng chứng", "`e5_gain_correlation.csv`"),
        ("tức khoảng 60 %, 20 % và 6 %", "tức khoảng " + listing([f"{100 * d['mc'][m]:.0f} %" for m in (5, 50, 500)]), "`e5_appendix_montecarlo.csv`"),
        ("không DP là 23/25 (α = 1) và 20/25 (α = 0,1); ε = 8 chỉ còn 14/25 và 15/25; ε ≤ 1 chỉ còn 1/25",
         f"không DP là {k0.loc[1.0, 'inf']}/25 và {k0.loc[0.1, 'inf']}/25; ε = 8 chỉ còn {k0.loc[1.0, '8']}/25 và {k0.loc[0.1, '8']}/25; ε = 1 còn {k0.loc[1.0, '1']}/25 ở mỗi mức; ε = 0,5 không còn cặp nào", "`e6_k0_by_eps.csv`"),
        ("Ngân hàng chỉ tự chọn DP khi chi phí tuyến tính và k ≥ 0,1",
         f"Ngân hàng chỉ chọn DP khi k ≥ 0,1, chủ yếu với chi phí tuyến tính ({lin.dp.sum()}/{len(lin)} lựa chọn, so với {oth.dp.sum()}/{len(oth)} ở hai dạng kia)", "`e6_choice_pairs.csv`"),
        ("chỉ còn 1–10 trong 25 cặp tham gia", f"chỉ còn {late.min()}–{late.max()} trong 25 cặp tham gia. Bỏ câu về ngân hàng có MLP local sụp, vì không còn ô sụp nào", "`e6_best_choice.csv`"),
        ("số ca gian lận khoảng −0,5", f"số ca gian lận là {n(d['rho'][1.0, 'n_fraud_train'], 2)} (α = 1) và {n(d['rho'][0.1, 'n_fraud_train'], 2)} (α = 0,1)", BG),
    ])
    big = lambda x: et.big(x).strip("$").replace(r"\,", " ")  # noqa: E731
    table("Mục 7.4.1: free-rider", [
        ("free-rider là ngân hàng nhỏ và tự train yếu",
         f"Không còn đúng. 3 trong 5 cặp cũ là lần train hỏng. Nhóm mới có {fr.n_pairs[0.1]} cặp, trung vị {big(fr.median_n_train[0.1])} mẫu, AUPRC tự train {n(fr.local_mlp_auprc[0.1])}, lợi ích {n(fr.gain_nodp[0.1], sign=True)}", "`e6_free_rider_groups.csv`"),
        ("Cả 5 cặp còn tham gia ở k = 0,05; 0,1 và 0,2", f"Ở k = 0,1 còn {joined('free_rider', 0.1)} (α = 0,1) và {joined('free_rider', 1.0)} (α = 1)", "`e6_free_rider.csv`"),
        ("là ngân hàng lớn, tự train đã tốt", f"Bỏ chữ \"lớn\": ở α = 0,1 trung vị số mẫu của hai nhóm bằng nhau ({big(ur.median_n_train[0.1])} và {big(fr.median_n_train[0.1])})", "`e6_free_rider_groups.csv`"),
        ("là +0,10 (α = 0,1) và +0,06 (α = 1)",
         f"là {n(d['sens'].rho_gain_contrib['ep100', 0.1], 2)} (α = 0,1) và {n(d['sens'].rho_gain_contrib['ep100', 1.0], 2)} (α = 1), dấu đổi theo mốc tự train nên chưa kết luận được", "`e6_baseline_sensitivity.csv`"),
        ("Mỗi nhóm chỉ có 3–5 cặp", f"Mỗi nhóm chỉ có {size[0]}–{size[-1]} cặp", "`e6_free_rider_groups.csv`"),
    ])
    count = {a: [int(sp.loc[(a, m)].n_gain_global_pos) for m in "8421"] for a in (1.0, 0.1)}
    table("Mục 7.6: Sparkov", [
        ("(2) Trần 100 epoch cho MLP tập trung và MLP local thay cho 30", "Chỉ còn đúng cho MLP **tập trung** (dừng sớm, trần 100 ở Sparkov, trần 30 ở ULB). MLP tự train của cả hai bộ giờ đều là 100 epoch cố định", "`LIMITATIONS.md`"),
        ("Mốc \"tự train\" không thống nhất giữa hai bộ.", "Bỏ cả đoạn", ""),
        ("MLP local và MLP tập trung của Sparkov dùng trần 100 epoch, của ULB trần 30", "MLP tập trung dừng sớm, trần 100 epoch ở Sparkov và 30 ở ULB; MLP tự train 100 epoch cố định ở cả hai bộ", "`LIMITATIONS.md`"),
        ("0,505 ± 0,043 / 0,406 ± 0,050 / 0,225 ± 0,080 (Bảng 7, MLP local)", " / ".join(loc["sparkov"][a] for a in A), "`e1_sparkov_local_ep100_runs.csv`"),
        ("+0,280 [+0,236; +0,325] ở α = 100 (25/25",
         f"{n(s300[100.0]['diff'], sign=True)} {ci(s300[100.0].ci_low, s300[100.0].ci_high, True)} ở α = 100 ({pairs(s300[100.0])}", FVL),
        ("+0,248 [+0,104; +0,391] ở α = 1 (23/25)", f"{n(s300[1.0]['diff'], sign=True)} {ci(s300[1.0].ci_low, s300[1.0].ci_high, True)} ở α = 1 ({pairs(s300[1.0])})", FVL),
        ("+0,100 [−0,148; +0,347] ở α = 0,1 (20/25)", f"{n(s300[0.1]['diff'], sign=True)} {ci(s300[0.1].ci_low, s300[0.1].ci_high, True)} ở α = 0,1 ({pairs(s300[0.1])})", FVL),
        ("Trên ULB, lợi ích ở α = 0,1 có ý nghĩa (+0,194)", f"Trên ULB, lợi ích ở α = 0,1 cũng chưa có ý nghĩa thống kê ({dp(0.1, 'off_same_cfg')})", E3V),
        ("hiệu nhỏ hơn: +0,139, +0,150 và +0,050", f"hiệu nhỏ hơn: {three(s100, True)}", FVL),
        ("0,674 / 0,406 / 0,547 / 0,225 (Bảng 8, MLP local)", f"{avg['ulb'][1.0]} / {avg['sparkov'][1.0]} / {avg['ulb'][0.1]} / {avg['sparkov'][0.1]}", "như Bảng 1 và 7"),
        ("chỉ 3–6/25 cặp (α = 1) và 5–12/25 cặp (α = 0,1)", f"chỉ {min(count[1.0])}–{max(count[1.0])}/25 cặp (α = 1) và {min(count[0.1])}–{max(count[0.1])}/25 cặp (α = 0,1)", SPV),
        ("các hiệu +0,280, +0,248, +0,100 của Sparkov", f"các hiệu {three(s300, True)} của Sparkov", FVL),
        ("hơn MLP local +0,092 và +0,194", f"hơn MLP tự train {dp(1.0, 'off_same_cfg')} và {dp(0.1, 'off_same_cfg')}", E3V),
        ("Report Sparkov cũng có bảng phụ lục với FedAvg 100 vòng và MLP trần 30; kết luận định tính không đổi.", "Bỏ, vì bảng đó dùng mốc cũ", ""),
        ("*(nên thêm)*", f"XGBoost tự train mạnh hơn hẳn MLP trên Sparkov: FedAvg 300 vòng chỉ ngang nó ở α = 100 ({n(sx[100.0]['diff'], sign=True)}) và thấp hơn ở α = 1 và 0,1 ({n(sx[1.0]['diff'], sign=True)} và {n(sx[0.1]['diff'], sign=True)}, chưa có ý nghĩa thống kê sau hiệu chỉnh Holm; CI, p và p Holm ở bảng phụ lục `sparkov_gain`)", FVL),
    ])
    table("Mục 8: Discussion", [
        ("(ε = 8 còn 14–15/25 cặp, ε ≤ 1 còn 1/25 khi không tính chi phí)",
         f"(ε = 8 còn {k0.loc[1.0, '8']}/25 cặp ở α = 1 và {k0.loc[0.1, '8']}/25 ở α = 0,1; ε = 1 còn {k0.loc[1.0, '1']}/25, khi không tính chi phí)", "`e6_k0_by_eps.csv`"),
        ("nhưng kết luận phụ thuộc vào dạng c(ε) do nhóm giả định",
         f"Thay bằng: Ở α = 0,1, kết luận này không phụ thuộc vào dạng c(ε) được giả định: với mọi ε hữu hạn, vòng lặp tham gia làm liên minh tan rã ngay cả khi k = 0 (trong ngân sách 300 vòng). "
         f"Ở α = 1 thì vẫn phụ thuộc: khi k = 0 còn {left[8.0]}/25 ngân hàng (ε = 8) và {left[4.0]}/25 (ε = 4)", "`e6_loop_summary.csv`"),
        ("Ngân hàng nhỏ chịu nhiễu nặng nhất cũng chính là nhóm được lợi nhiều nhất từ FL (ít ca gian lận)",
         f"Bỏ. Được lợi nhiều hơn là ngân hàng ít *ca gian lận*, không phải ngân hàng ít *mẫu*: tương quan hạng giữa lợi ích và số mẫu là {n(d['rho'][1.0, 'n_train'], 2)} (α = 1) và {n(d['rho'][0.1, 'n_train'], 2, True)} (α = 0,1)", BG),
        ("ngân hàng lớn tự train đã tốt đóng góp nhiều nhưng lợi ích gần 0", "ngân hàng tự train đã tốt, đóng góp nhiều nhưng lợi ích gần 0", "`e6_free_rider_groups.csv`"),
        ("(0/3 ở α = 0,1 và 0/4 ở α = 1)", f"({joined('under_rewarded', 0.1)} ở α = 0,1 và {joined('under_rewarded', 1.0)} ở α = 1)", "`e6_free_rider.csv`"),
        ("mỗi nhóm có 3–5 cặp", f"mỗi nhóm có {size[0]}–{size[-1]} cặp", "`e6_free_rider_groups.csv`"),
        ("Đóng góp và lợi ích nhận được còn ngược chiều ở α = 1", "Bỏ câu này (phần lớn do cách tính)", "`e5_gain_correlation.csv`"),
    ])
    gap = d["single"]
    table("Mục 9: Limitations", [
        ("khoảng tin cậy rộng (±0,09 ở α = 1, ±0,15–0,25 ở α = 0,1), không đủ phân biệt mức chênh 0,03–0,05",
         f"khoảng tin cậy rộng, nhất là ở α = 0,1 (±{n(min(h01), 2)} đến ±{n(max(h01), 2)} khi có DP)", E3V),
        ("trần 100 epoch cho MLP baseline (ULB: 30), nên mốc \"tự train\" giữa hai dataset không cùng ngân sách",
         "Bỏ, cùng câu sau về 6/25 lần chạm trần. Thay bằng: quy tắc 100 epoch được chọn sau khi phát hiện bản dừng sớm bị hỏng", "`LIMITATIONS.md`"),
        ("(chuyển khoản theo Shapley trong E6 vẫn dùng số giả)", "(E6 chưa có chuyển khoản theo Shapley)", "code số giả đã xoá"),
        ("còn E2 và E6 dùng MLP local dừng sớm; ở α = 0,1 hai mốc lệch trung bình 0,12 và thứ hạng ngược chiều",
         f"còn E2 và E6 dùng MLP tự train 100 epoch; hai mốc lệch trung bình {listing([n(abs(gap[a])) for a in A])} (α = 100, 1 và 0,1)", "`local_mlp_vs_e5.csv`"),
        ("không mô phỏng việc rời đi", "Bỏ, vì vòng lặp tham gia đã mô phỏng. Thay bằng: ngân hàng chỉ nhìn vòng hiện tại, đã rời thì không quay lại, và cả liên minh dùng chung một ε", "`docs/E6_LOOP_REPORT.md`"),
        ("mỗi nhóm chỉ có 3–5 cặp", f"mỗi nhóm chỉ có {size[0]}–{size[-1]} cặp", "`e6_free_rider_groups.csv`"),
    ])
    c = lambda a, m: n(e3.loc[(a, m)].auprc_mean)  # noqa: E731
    mu = pd.read_csv(RES / "e2_fedprox_mu_sweep.csv").set_index("mu")
    out.append(f"""## 3. Lệch ở chữ số cuối do làm tròn hai lần

| Chỗ | Bản Word | Đúng (làm tròn từ số gốc) |
|---|---|---|
| E3, α = 1, chỉ cắt | 0,757 ± 0,022 | {c(1.0, 'clip_only')} ± {n(e3.loc[(1.0, 'clip_only')].auprc_std)} |
| E3, α = 1, không DP 300 vòng | 0,766 ± 0,013 | {c(1.0, 'off_same_cfg')} ± {n(e3.loc[(1.0, 'off_same_cfg')].auprc_std)} |
| E3, α = 0,1, không DP 300 vòng | 0,742 ± 0,036 | {c(0.1, 'off_same_cfg')} ± {n(e3.loc[(0.1, 'off_same_cfg')].auprc_std)} |
| E2, chọn μ, μ = 0,001 | test 0,697 | {n(mu.final_test_auprc[0.001])} |

Ba ô E3 lặp lại ở mục 7.6 (Bảng 8 và đoạn "Hai mốc FL"). Bảng trong `paper/tables/` đã dùng số đúng.

## 4. Không phải sửa

Mục 1, 5, 7.5 (E4), 8.1, 8.4 và 8.5: đã đối chiếu, không có số nào phụ thuộc mốc tự train. Ở mục 6.2, 6.3 và 6.4, các số AUPRC, FedProx − FedAvg, độ lệch client, σ và số lần sụp giữ nguyên.

## 5. Chỗ cần nhắc tới hình và bảng

Để thân bài còn dưới 12 trang, thân bài chỉ giữ hình và bảng chính, phần còn lại nằm ở phụ lục. Mỗi hình, bảng cần ít nhất một câu nhắc tới. Hình và bảng của E5, E6 đã có sẵn trong phần chữ.

| Mục | Sau cụm chữ này trong bản Word | Viết thêm | Ghi chú |
|---|---|---|---|""")
    out.extend(f"| {s} | {a} | `{b}` | {''.join(note)} |" for s, a, b, *note in MENTIONS)
    out.append("""
## 6. Ghi chú nội bộ, không đưa vào bài

Bỏ cả mục 0 và mục 11. Trong phần chữ, không để tên thành viên, tên file, chữ "report" hay ngày chạy.

| Mục | Cụm chữ | Xử lý |
|---|---|---|""")
    out.extend(f"| {s} | {a} | {b} |" for s, a, b in NOTES)
    out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.write_text(build(), encoding="utf-8", newline="\n")
    print("Đã ghi", OUT.relative_to(ROOT))
