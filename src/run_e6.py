"""E6: ngân hàng có muốn tham gia FL không, tuỳ ε và chi phí riêng tư (không train).

    python src/run_e6.py --smoke
    python src/run_e6.py                        # mốc chính: MLP local 100 epoch
    python src/run_e6.py --baseline earlystop   # mốc cũ (dừng sớm), để so trước/sau; tương tự ep300,
                                                # xgb_local, local_best, e5_single (độ nhạy)

Với mỗi (alpha, seed, ngân hàng) và mỗi lựa chọn ε (hoặc ε = ∞, tức không DP):
    U = gain_global(ε) - c(ε; k)
gain_global lấy từ E3 v2: AUPRC test toàn cục của FedAvg (có DP) trừ AUPRC (test toàn cục) của mốc local.
Mốc local (từ 23/12/2026): MLP local 100 epoch cố định, epoch cuối (results/e3_v2_bank_gain.csv). Các mốc khác
đọc results/e3_v2_bank_gain{hậu tố}.csv và ghi e6_*{hậu tố}.csv, figures/e6_*{hậu tố}.* (BASELINES dưới đây):
earlystop = MLP local dừng sớm cũ (bản Hùng đã dùng; chạy lại phải ra đúng số cũ), ep300, xgb_local,
local_best (MLP ep100 hoặc XGBoost chọn theo val), e5_single (v({i}) của E5).
gain_own (nếu file nguồn có): như gain_global nhưng trên test RIÊNG của ngân hàng. Chỉ để MÔ TẢ: test riêng rất
nhiễu (ít ca gian lận), không dùng để chia nhóm hay quyết định tham gia.
c là một trong 3 dạng chi phí riêng tư trong privacy_cost.py, k là chi phí tối đa.
Ngân hàng tham gia nếu có lựa chọn với U > 0; không tham gia thì U = 0.
Lựa chọn ε tốt nhất của từng (alpha, seed, ngân hàng) ở mỗi (dạng chi phí, k) ghi vào e6_choice_pairs{hậu tố}.csv
(participate = U > 0); đếm theo eps thì ra đúng các cột n_eps_* của e6_best_choice{hậu tố}.csv.

Tình huống free-rider (cần kết quả E5 trong results/, bỏ qua nếu chưa có): trong từng (alpha, seed),
so lợi ích khi không DP (gain_global của FedAvg 100 vòng, mode "off") với đóng góp (mặc định leave-one-out v(N) − v(N∖{i}) từ e5_coalitions.csv; hoặc Shapley), mỗi thứ so với trung vị
của 5 ngân hàng:
  free_rider     lợi ích cao hơn trung vị, đóng góp thấp hơn trung vị  (được nhiều, góp ít)
  under_rewarded đóng góp cao hơn trung vị, lợi ích thấp hơn trung vị  (góp nhiều, được ít)
  other          còn lại
Rồi xem mỗi nhóm có còn muốn tham gia khi ε và k đổi.

Giả định (ghi vào LIMITATIONS.md):
- gain_global(ε) đo khi CẢ 5 ngân hàng cùng dùng ε, nên đây là quyết định "vào liên minh 5
  ngân hàng hay không", không mô phỏng việc rời đi làm liên minh thay đổi (cần train lại).
- c(ε) và k là giả định mô hình, không đo được từ dữ liệu: kết luận phải đúng với nhiều k, nhiều dạng c.
- Lợi ích ở ε nhỏ là trong ngân sách 300 vòng, chưa hội tụ (xem LIMITATIONS.md).
- Đóng góp của E5 tính cho FedAvg KHÔNG DP, nên nhóm free-rider được xác định khi không DP rồi giữ nguyên
  cho mọi ε. Mỗi nhóm chỉ có vài cặp trong 25 cặp, nên chỉ đọc theo hướng, không kết luận số.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import privacy_cost as pc
from config import load_config
from report_e2 import INK, MUTED, style

ROOT = Path(__file__).resolve().parents[1]
COST = {"linear": pc.cost_linear, "log": pc.cost_log, "saturating": pc.cost_saturating}
KEY = ["alpha", "seed", "bank_id"]
GROUPS = ["free_rider", "under_rewarded", "other"]
# mốc local -> hậu tố của file nguồn (report_e3.COMPARATORS) và của file kết quả E6
BASELINES = {"ep100": "", "earlystop": "_earlystop", "ep300": "_ep300", "xgb_local": "_xgb_local",
             "local_best": "_local_best", "e5_single": "_e5_single"}
# tên hiển thị trên hình (mã "local_best" giữ nguyên trong tên file và CLI)
BASELINE_LABEL = {"ep100": "MLP local 100 epoch", "earlystop": "MLP local dừng sớm (mốc cũ)",
                  "ep300": "MLP local 300 epoch", "xgb_local": "XGBoost local",
                  "local_best": "local chọn theo validation", "e5_single": "v({i}) của E5"}


def with_suffix(path, suffix):
    p = Path(path)
    return p.with_name(p.stem + suffix + p.suffix)


def options(cfg):
    """Mỗi dòng: (alpha, seed, bank_id, eps, gain). eps = inf là không DP."""
    g = pd.read_csv(ROOT / cfg["source"])
    g["mode"] = g["mode"].astype(str)
    g = g[g.alpha.isin([float(a) for a in cfg["alphas"]])]
    names = {f"{e:g}": float(e) for e in cfg["eps"]} | {cfg["no_dp_mode"]: np.inf}
    g = g[g["mode"].isin(names)].copy()
    g["eps"] = g["mode"].map(names)
    g["bank_id"] = g["bank_id"].astype(int)
    return g[KEY + ["eps", "gain_global"]]


def contributions(cfg):
    """Đóng góp của từng (alpha, seed, bank_id) từ E5; (None, tên) nếu chưa có file."""
    fr = cfg.get("free_rider", {})
    method = fr.get("contribution", "loo")
    variant = fr.get("variant", "min20")
    if method == "shapley":
        path = ROOT / "results" / "e5_shapley.csv"
        if not path.exists():
            return None, method
        s = pd.read_csv(path)
        return s[s.variant == variant][KEY + ["shapley"]].rename(columns={"shapley": "contrib"}), method
    if method != "loo":
        raise ValueError('free_rider.contribution phải là "loo" hoặc "shapley"')
    path = ROOT / "results" / "e5_coalitions.csv"
    if not path.exists():
        return None, method
    c = pd.read_csv(path, dtype={"banks": str}, keep_default_na=False)
    c = c[c.variant == variant].assign(v=lambda x: pd.to_numeric(x.final_round_auprc))
    rows = []
    for (al, sd), g in c.groupby(["alpha", "seed"]):
        v = {frozenset(int(x) for x in b.split("|")) if b else frozenset(): x for b, x in zip(g.banks, g.v)}
        full = frozenset(range(5))
        # đóng góp leave-one-out: v(cả 5) - v(bỏ ngân hàng i); đã loại phần "tự train" của i
        rows += [{"alpha": al, "seed": sd, "bank_id": i, "contrib": v[full] - v[full - {i}]} for i in range(5)]
    return pd.DataFrame(rows), method


def free_rider_groups(opt, cfg):
    """Gán nhóm cho từng (alpha, seed, bank_id); None nếu chưa có kết quả E5."""
    fr = cfg.get("free_rider", {})
    contrib, method = contributions(cfg)
    if contrib is None:
        print("\nChưa có kết quả E5: bỏ qua tình huống free-rider (chạy E5 trước).")
        return None
    # lợi ích không DP lấy từ FedAvg 100 vòng (mode "off"), cùng cấu hình với E5
    if not isinstance(fr.get("gain_mode", "off"), str):   # YAML đọc off không ngoặc thành False
        raise ValueError('gain_mode phải viết trong ngoặc kép: "off"')
    g = pd.read_csv(ROOT / cfg["source"])
    g = g[(g["mode"].astype(str) == fr.get("gain_mode", "off")) & g.alpha.isin([float(x) for x in cfg["alphas"]])]
    if "gain_own" not in g:
        g = g.assign(gain_own=np.nan)
    ref = g.assign(bank_id=g.bank_id.astype(int))[KEY + ["gain_global", "gain_own", "local_auprc_global"]].rename(
        columns={"gain_global": "gain_nodp", "gain_own": "gain_own_nodp"})
    if ref.empty:
        raise RuntimeError("Không có dòng lợi ích không DP cho tình huống free-rider (kiểm tra gain_mode)")
    d = ref.merge(contrib, on=KEY, how="left")
    if d.contrib.isna().any():
        raise RuntimeError("Thiếu đóng góp cho một số (alpha, seed, bank_id); kiểm tra kết quả E5")
    med = d.groupby(["alpha", "seed"])[["gain_nodp", "contrib"]].transform("median")
    d["group"] = np.select(
        [(d.gain_nodp > med.gain_nodp) & (d.contrib < med.contrib),
         (d.contrib > med.contrib) & (d.gain_nodp < med.gain_nodp)],
        ["free_rider", "under_rewarded"], default="other")
    rho = (d.assign(rg=d.groupby(["alpha", "seed"]).gain_nodp.rank(),
                    rs=d.groupby(["alpha", "seed"]).contrib.rank())
           .groupby(["alpha", "seed"]).apply(lambda x: x.rg.corr(x.rs), include_groups=False)
           .groupby("alpha").mean())
    print(f"\nĐóng góp = {method}. Tương quan hạng giữa lợi ích (không DP) và đóng góp, trung bình theo seed:")
    print(rho.round(2).to_string())
    print("Số cặp (ngân hàng, seed) mỗi nhóm:")
    print(d.groupby(["alpha", "group"]).size().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0))
    d["contribution_method"] = method
    return d[KEY + ["group", "gain_nodp", "contrib", "contribution_method", "gain_own_nodp", "local_auprc_global"]]


def group_profile(grp, out, suffix=""):
    """Đặc điểm trung bình của từng nhóm (kích thước, số ca gian lận, AUPRC local) → e6_free_rider_groups.csv.
    local_mlp_auprc = AUPRC (test toàn cục) của mốc local đang dùng (tên cột giữ như cũ). gain_own_nodp: mô tả."""
    info = pd.read_csv(ROOT / "results" / "e5_bank_info.csv")[KEY + ["n_train", "n_fraud_train"]]
    g = grp.merge(info, on=KEY)
    prof = g.groupby(["alpha", "group"]).agg(
        n_pairs=("bank_id", "size"), gain_nodp=("gain_nodp", "mean"), contribution=("contrib", "mean"),
        median_n_fraud_train=("n_fraud_train", "median"), median_n_train=("n_train", "median"),
        local_mlp_auprc=("local_auprc_global", "mean"), gain_own_nodp=("gain_own_nodp", "mean"),
        n_gain_own_pos=("gain_own_nodp", lambda x: int((x > 0).sum())),
        n_gain_own=("gain_own_nodp", "count")).reset_index()
    prof["contribution_method"] = grp.contribution_method.iloc[0]
    prof.to_csv(out / f"e6_free_rider_groups{suffix}.csv", index=False)
    print("\nĐặc điểm nhóm:")
    print(prof.drop(columns="contribution_method").round(3).to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "e6.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="không dùng, giữ cho đúng quy ước")
    ap.add_argument("--baseline", choices=list(BASELINES), default=None,
                    help="mốc local của gain_global (mặc định: baseline trong config, tức ep100)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.smoke)
    baseline = a.baseline or cfg.get("baseline", "ep100")
    suffix = BASELINES[baseline]
    cfg["source"] = str(with_suffix(cfg["source"], suffix))
    suffix += cfg.get("out_suffix", "")   # dataset khác ULB: không ghi đè e6_*.csv
    print(f"Mốc local: {baseline}; nguồn {cfg['source']}")
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    fig_dir = ROOT / "figures" / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if cfg["eps_cap"] <= max(cfg["eps"]):
        raise ValueError("eps_cap phải lớn hơn ε lớn nhất trong lưới (xem e6.yaml)")
    pc.EPS_MAX = float(cfg["eps_cap"])   # các hàm chi phí đọc biến này mỗi lần gọi

    opt = options(cfg)
    eps_all = sorted(opt.eps.unique())
    n_expected = len(cfg["alphas"]) * 5 * 5 * len(eps_all)
    if len(opt) != n_expected:
        raise RuntimeError(f"Dữ liệu lợi ích có {len(opt)} dòng, cần {n_expected}: thiếu ε hoặc seed.")
    grp = free_rider_groups(opt, cfg) if cfg.get("free_rider") else None   # null: không có E5 cho dataset này
    if grp is not None:
        group_profile(grp, out, suffix)

    # lợi ích trung bình theo ngân hàng, chưa trừ chi phí
    bank = (opt.groupby(["alpha", "bank_id", "eps"]).gain_global
            .agg(mean_gain="mean", n_pos=lambda x: int((x > 0).sum()), n_seeds="count").reset_index())
    bank.to_csv(out / f"e6_bank_gain_mean{suffix}.csv", index=False)

    part, best, frs, choice = [], [], [], []
    for form, fn in COST.items():
        if form not in cfg["cost_forms"]:
            continue
        for k in cfg["k_grid"]:
            d = opt.assign(cost=fn(opt.eps.to_numpy(), k))
            d["U"] = d.gain_global - d.cost
            for al, da in d.groupby("alpha"):
                pairs = da[KEY[1:]].drop_duplicates().shape[0]
                for e, de in da.groupby("eps"):
                    part.append({"alpha": al, "cost_form": form, "k": k, "eps": e, "n_pairs": pairs,
                                 "n_join": int((de.U > 0).sum()), "mean_U": de.U.mean()})
                top = da.loc[da.groupby(KEY[1:]).U.idxmax()]
                choice.append(top[KEY + ["eps", "gain_global", "cost", "U"]].assign(
                    cost_form=form, k=k, participate=top.U > 0))
                join = top[top.U > 0]
                row = {"alpha": al, "cost_form": form, "k": k, "n_pairs": pairs, "n_join": len(join),
                       "n_none": pairs - len(join)}
                row |= {f"n_eps_{e:g}": int((join.eps == e).sum()) for e in eps_all}
                best.append(row)
                if grp is not None:
                    g = grp[grp.alpha == al]
                    tg = top.merge(g, on=KEY)
                    for name in GROUPS:
                        sub, n = tg[tg.group == name], int((g.group == name).sum())
                        frs.append({"alpha": al, "cost_form": form, "k": k, "group": name, "n_pairs": n,
                                    "n_join_best": int((sub.U > 0).sum()),
                                    "n_join_nodp": int((da[np.isinf(da.eps)].merge(g, on=KEY)
                                                        .query("group == @name").U > 0).sum())})
    part, best = pd.DataFrame(part), pd.DataFrame(best)
    part["eps_cap"] = best["eps_cap"] = pc.EPS_MAX
    part.to_csv(out / f"e6_participation{suffix}.csv", index=False)
    best.to_csv(out / f"e6_best_choice{suffix}.csv", index=False)
    # lựa chọn ε tốt nhất của từng (alpha, seed, ngân hàng) ở mỗi (dạng chi phí, k); participate = U > 0.
    # Đếm các dòng participate theo eps thì ra đúng các cột n_eps_* của e6_best_choice.csv.
    choice = pd.concat(choice, ignore_index=True)[["alpha", "cost_form", "k", "seed", "bank_id", "eps",
                                                   "gain_global", "cost", "U", "participate"]]
    choice["eps_cap"] = pc.EPS_MAX
    choice.to_csv(out / f"e6_choice_pairs{suffix}.csv", index=False)

    for al, b in best.groupby("alpha"):
        print(f"\nalpha = {al:g}: số cặp (ngân hàng, seed) tham gia khi chọn ε tốt nhất (tối đa {b.n_pairs.iloc[0]})")
        print(b.pivot(index="k", columns="cost_form", values="n_join").to_string())

    if frs:
        fr = pd.DataFrame(frs)
        fr["eps_cap"] = pc.EPS_MAX
        fr["contribution_method"] = grp.contribution_method.iloc[0]
        fr.to_csv(out / f"e6_free_rider{suffix}.csv", index=False)
        kk = cfg["k_grid"][len(cfg["k_grid"]) // 2]
        print(f"\nTình huống free-rider, k = {kk:g}: số cặp tham gia / số cặp của nhóm (chọn ε tốt nhất)")
        t = fr[(fr.k == kk)].assign(v=lambda x: x.n_join_best.astype(str) + "/" + x.n_pairs.astype(str))
        print(t.pivot(index=["alpha", "group"], columns="cost_form", values="v").to_string())
        plot_groups(fr, fig_dir, suffix, BASELINE_LABEL[baseline])
        grp.to_csv(out / f"e6_free_rider_pairs{suffix}.csv", index=False)

    plot_eps(part, eps_all, fig_dir, cfg, suffix, BASELINE_LABEL[baseline])
    print("\nĐã ghi các file e6_*.csv và hình e6_*.png")


def plot_eps(part, eps_all, fig_dir, cfg, suffix="", baseline_label=""):
    forms = [f for f in COST if f in cfg["cost_forms"]]
    alphas = sorted(part.alpha.unique(), reverse=True)
    form_label = {"linear": "tuyến tính", "log": "log", "saturating": "bão hòa"}
    ks = sorted(part.k.unique())
    shade = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(ks)))   # k nhỏ: đậm, k lớn: nhạt
    fig, ax = plt.subplots(len(alphas), len(forms), figsize=(3.6 * len(forms), 3.1 * len(alphas)),
                           sharex=True, sharey=True, squeeze=False)
    xs = list(range(len(eps_all)))
    labels = [("∞" if np.isinf(e) else f"{e:g}") for e in eps_all]
    for i, al in enumerate(alphas):
        for j, form in enumerate(forms):
            a = ax[i][j]
            for c, (k, dk) in zip(shade, part[(part.alpha == al) & (part.cost_form == form)].groupby("k")):
                dk = dk.sort_values("eps")
                a.plot(xs, dk.n_join / dk.n_pairs, color=c, marker="o", ms=4, lw=1.5, label=f"k = {k:g}")
            style(a)
            a.set_title(f"α = {al:g}, c = {form_label.get(form, form)}", fontsize=10, color=INK)
            a.set_xticks(xs, labels)
            a.set_ylim(-0.04, 1.06)
            if i == len(alphas) - 1:
                a.set_xlabel("ε (∞ = không DP)", color=INK)
            if j == 0:
                a.set_ylabel("Tỉ lệ cặp có U > 0", color=INK)
        ax[i][-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("E6: tỉ lệ cặp (ngân hàng, seed) muốn tham gia ở từng mức ε"
                 + (f"\nmốc local: {baseline_label}" if baseline_label else ""), fontsize=10.5, color=INK)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"e6_participation{suffix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_groups(fr, fig_dir, suffix="", baseline_label=""):
    forms = list(dict.fromkeys(fr.cost_form))
    alphas = sorted(fr.alpha.unique(), reverse=True)
    form_label = {"linear": "tuyến tính", "log": "log", "saturating": "bão hòa"}
    grp_style = {
        "free_rider": ("free-rider", "#f47230", "o", "-"),
        "under_rewarded": ("đóng góp cao, lợi ích thấp", "#257de0", "s", "-"),
        "other": ("khác", MUTED, "^", "--"),
    }
    fig, ax = plt.subplots(len(alphas), len(forms), figsize=(3.6 * len(forms), 3.1 * len(alphas)),
                           sharex=True, sharey=True, squeeze=False)
    for i, al in enumerate(alphas):
        for j, form in enumerate(forms):
            a = ax[i][j]
            for name in GROUPS:
                d = fr[(fr.alpha == al) & (fr.cost_form == form) & (fr.group == name)].sort_values("k")
                if d.empty or d.n_pairs.iloc[0] == 0:
                    continue
                lab, color, marker, ls = grp_style[name]
                a.plot(d.k, d.n_join_best / d.n_pairs, color=color, marker=marker, ms=5,
                       lw=1.8 if name != "other" else 1.2, ls=ls,
                       label=f"{lab} (n = {int(d.n_pairs.iloc[0])})")
            style(a)
            a.set_title(f"α = {al:g}, c = {form_label.get(form, form)}", fontsize=10, color=INK)
            a.set_ylim(-0.04, 1.06)
            if i == len(alphas) - 1:
                a.set_xlabel("k (chi phí riêng tư tối đa)", color=INK)
            if j == 0:
                a.set_ylabel("Tỉ lệ còn tham gia", color=INK)
        ax[i][-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("E6: tỉ lệ tham gia theo nhóm free-rider khi chọn ε tối ưu (đóng góp = leave-one-out)"
                 + (f"\nmốc local: {baseline_label}" if baseline_label else ""), fontsize=10.5, color=INK)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"e6_free_rider{suffix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
