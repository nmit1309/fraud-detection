"""Ghi docs/EXT_REPORT.md từ results/ (thí nghiệm bổ sung A–J). Chỉ đọc CSV, không train.

    $env:PYTHONIOENCODING = "utf-8"
    python src/report_ext.py; python src/report_ext2.py; python src/report_ext3.py
    python scripts/make_ext_report.py

Câu kết luận nào phụ thuộc số liệu thì có assert đi kèm: số đổi làm kết luận sai thì script dừng.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHAS = (100.0, 1.0, 0.1)
AN = {100.0: "100", 1.0: "1", 0.1: "0,1"}


def rd(name, **kw):
    return pd.read_csv(RES / f"{name}.csv", **kw)


def num(x, d=3, sign=False):
    if pd.isna(x):
        return "–"
    s = f"{x:{'+' if sign else ''}.{d}f}"
    if float(s) == 0:
        s = s.replace("-", "+" if sign else "")
    return s.replace(".", ",").replace("-", "−")


def pv(p):
    return "–" if pd.isna(p) else "< 0,001" if p < 1e-3 else num(p)


def ci(lo, hi, d=3, sign=True):
    return f"[{num(lo, d, sign)}; {num(hi, d, sign)}]"


def pick(d, **k):
    for c, v in k.items():
        d = d[np.isclose(d[c], v) if isinstance(v, float) else d[c] == v]
    assert len(d) == 1, (k, len(d))
    return d.iloc[0]


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


# ---------- A, B ----------
mu = rd("ext_mu_tune").groupby("mu").final_val_auprc.mean()
assert mu.idxmax() == 0.01
FV = rd("ext_fl_vs_local")
FLN = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedxgb": "XGBoost liên kết", "fedavg_uniform": "Tổng hợp đều"}
CPN = {"mlp_ep100": "MLP local", "xgboost": "XGBoost local", "fedavg": "FedAvg", "mlp_local": "MLP local",
       "xgb_local": "XGBoost local", "xgb_pooled": "XGBoost gộp dữ liệu"}
PAIRS = [("fedavg", "mlp_ep100"), ("fedavg", "xgboost"), ("fedprox", "mlp_ep100"), ("fedprox", "xgboost"),
         ("fedprox", "fedavg")]


def B(fl, comp, al, seeds="all10"):
    return pick(FV, seeds=seeds, fl=fl, comparator=comp, alpha=al)


rows_b = []
for f, c in PAIRS:
    for al in ALPHAS:
        r, n5, o5 = B(f, c, al), B(f, c, al, "new5"), B(f, c, al, "old5")
        assert np.sign(r["diff"]) == np.sign(n5["diff"]), "phân tích lặp lại trái dấu: phải nêu rõ"
        rows_b.append([f"{FLN[f]} − {CPN[c]}", AN[al], f"{num(r['diff'], sign=True)} {ci(r.ci_low, r.ci_high)}",
                       pv(r.p_holm), f"{r.seeds_won}/10",
                       "–" if pd.isna(r.n_pairs) else f"{int(r.n_gain_global_pos)}/{int(r.n_pairs)}",
                       num(n5["diff"], sign=True), pv(n5.p_holm), num(o5["diff"], sign=True), pv(o5.p_holm)])
for al in ALPHAS:
    assert B("fedavg", "mlp_ep100", al).p_holm < .05 and B("fedprox", "xgboost", al).p_holm < .05
    assert B("fedprox", "xgboost", al, "new5").p_holm < .05 < B("fedavg", "xgboost", al, "new5").p_holm
assert B("fedavg", "xgboost", 100.).p_holm < .05 and B("fedavg", "xgboost", .1).p_holm < .05
assert B("fedavg", "xgboost", 1.).p_holm > .05 > B("fedprox", "fedavg", 1.).p_holm
assert B("fedprox", "fedavg", 1., "new5").p_holm < .05 < B("fedprox", "fedavg", .1).p_holm
xb = {al: B("fedavg", "xgboost", al) for al in ALPHAS}

# ---------- C, H (canary) ----------
CA = rd("ext_canary_attacks_summary", dtype={"mode": str})
MN = {"off": "không DP", "clip_only": "clip-only", "8": "ε = 8", "2": "ε = 2"}
ATK = {"final": "người ngoài (mô hình cuối)", "participant": "ngân hàng tham gia (mọi mô hình toàn cục)",
       "server": "máy chủ (mọi bản cập nhật)"}


def C(a, m):
    return pick(CA, attack=a, mode=m)


rows_c = [[ATK[a], MN[m], f"{num(r.auc_mean)} {ci(r.auc_ci_low, r.auc_ci_high, sign=False)}", pv(r.p_vs_half),
           num(r.tpr1_mean), "–" if m == "off" else f"{num(r.diff_off, sign=True)} {ci(r.diff_ci_low, r.diff_ci_high)}",
           pv(r.diff_p_holm), num(r.eps_lb_max, 2)]
          for a in ATK for m in MN for r in [C(a, m)]]
assert all(C(a, "off").auc_ci_low > .5 for a in ATK) and int(CA.n_violation_all_scopes.sum()) == 0
assert all(C(a, m).diff_off < 0 and C(a, m).diff_p_holm < .05 for a in ("final", "participant") for m in ("8", "2"))
assert all(C("server", m).diff_off < 0 and C("server", m).diff_p_holm > .05 for m in ("8", "2")) and C("final", "8").auc_ci_low > .5
assert all(C(a, "clip_only").diff_p_holm > .05 for a in ATK)

# ---------- D, H (LiRA) ----------
LI = rd("ext2_lira_summary", dtype={"mode": str})
LN = {"loss": "loss, mô hình cuối (như E4)", "lira": "LiRA, mô hình cuối", "participant": "ngân hàng tham gia, thô",
      "participant_lira": "ngân hàng tham gia + LiRA", "server": "máy chủ, thô", "server_lira": "máy chủ + LiRA"}
GN = {"fraud": "gian lận", "legit": "hợp lệ"}


def L(g, a, m="off"):
    return pick(LI, mode=m, group=g, attack=a)


_l0 = rd("ext2_lira")
_l0 = _l0[_l0.seed == 0].assign(mode=lambda t: t["mode"].astype(str)).groupby(["mode", "group", "attack"]).auc.mean()


def L0(g, a, m="off"):
    """AUC trung bình 32 mục tiêu ở cách chia 0: cách chia duy nhất có cả hai mức, nên so được với nhau."""
    return _l0[m, g, a]


assert all(abs(L0(g, a, "8") - L(g, a, "8").auc_mean) < 1e-9 for g in GN for a in LN)
rows_d = [[GN[g], LN[a], f"{num(r.auc_mean)} {ci(r.auc_ci_low, r.auc_ci_high, sign=False)}", pv(r.auc_p_holm),
           num(r["tpr_at_fpr_0.01_mean"]), num(L0(g, a)), num(L0(g, a, "8")), num(L(g, a, "8")["tpr_at_fpr_0.01_mean"])]
          for g in GN for a in LN for r in [L(g, a)]]
assert all(L(g, a).auc_p_holm < .05 and L(g, a).auc_mean > .5 for g in GN for a in ("lira", "server_lira", "participant_lira"))
assert all(L0("fraud", a) - L0("fraud", a, "8") > (.02 if a != "server_lira" else 0) for a in LN)
assert L0("fraud", "server_lira") - L0("fraud", "server_lira", "8") < .02 and L0("fraud", "server_lira", "8") > .55
lira_dp = [L(g, a, "8").auc_mean for g in GN for a in LN]

# ---------- E ----------
CO, BE = rd("cost_compare"), rd("cost_breakeven")
DS = {"ulb": "ULB", "sparkov": "Sparkov"}


def E(ds, f, c, al, pol="own_val", k=2.5):
    return pick(CO, dataset=ds, fl=f, comparator=c, alpha=al, fl_policy=pol, alert_cost=k)


rows_e = [[DS[ds], f"{FLN[f]} − {CPN[c]}", AN[al], num(r.a_mean), num(r.b_mean),
           f"{num(r['diff'], sign=True)} {ci(r.ci_low, r.ci_high)}", pv(r.p_holm),
           f"{num(q['diff'], sign=True)}", pv(q.p_holm)]
          for ds in DS for f in ("fedavg", "fedxgb") for c in ("mlp_local", "xgb_local") for al in ALPHAS
          for r, q in [(E(ds, f, c, al), E(ds, f, c, al, "pooled_val"))]]
assert all(E("ulb", f, c, al).p_holm > .05 for f in ("fedavg", "fedxgb") for c in ("mlp_local", "xgb_local") for al in ALPHAS)
assert all(E("sparkov", "fedxgb", "mlp_local", al).p_holm < .05 < E("sparkov", "fedxgb", "xgb_local", al).p_holm for al in ALPHAS)
assert all(E("sparkov", "fedavg", "xgb_local", al).ci_high < 0 and E("sparkov", "fedavg", "xgb_local", al).p_holm < .05 for al in (100., .1))
fin = BE[BE.system.str.startswith("eps")]
assert not (fin.ci_low > 0).any()
sp = fin[(fin.dataset == "sparkov") & (fin.alert_cost == 2.5)]
assert (sp.ci_high < 0).all()
rows_be = [[DS[ds], AN[al], s.replace("eps", "ε = ").replace(".", ","),
            *(f"{num(r.breakeven_mean, 0, True)} {ci(r.ci_low, r.ci_high, 0)}" for c in ("mlp_local", "xgb_local")
              for r in [pick(BE, dataset=ds, alert_cost=2.5, comparator=c, system=s, alpha=al)])]
           for ds in DS for al in (1., .1) for s in ("eps8", "eps4", "eps2")]

# ---------- F ----------
SK, SE4 = rd("ext2_sparkov_compare"), rd("e4_sparkov_mia_summary", dtype={"mode": str})
smu = rd("ext2_sparkov_mu").groupby("mu").final_val_auprc.mean()
assert smu.idxmax() == 0.01
rows_f = [[f"{FLN[r.fl]} − {CPN[r.comparator]}", AN[r.alpha], num(r.a_mean), num(r.b_mean),
           f"{num(r['diff'], sign=True)} {ci(r.ci_low, r.ci_high)}", pv(r.p), pv(r.p_holm)] for _, r in SK.iterrows()]
f_ = SK[SK.fl == "fedprox"]
assert (f_[f_.comparator.isin(["xgb_local", "fedavg"])].p_holm > .05).all()
assert SE4.n_violation_all_rows.max() == 0 and (SE4.p_holm_all > .05).all()
bc, bx = rd("e6_best_choice_sparkov"), rd("e6_best_choice_xgb_local_sparkov")
EPS = [c for c in bc if c.startswith("n_eps_") and c != "n_eps_inf"]
assert bc[EPS].to_numpy().sum() == 0
nx = int(bx[EPS].to_numpy().sum())
join = lambda t, al, k: int(pick(t, alpha=al, k=float(k), cost_form="linear").n_join)
assert nx == 0
rows_e6 = [[AN[al], num(k, 2), f"{join(bc, al, k)}/25", f"{join(bx, al, k)}/25"] for al in (1., .1) for k in (0, .05, .1, .2)]

# ---------- G ----------
XC = rd("ext2_fedxgb_compare")


def G(ds, c, al, fl="fedxgb"):
    return pick(XC, dataset=ds, fl=fl, comparator=c, alpha=al)


rows_g = [[DS[ds], AN[al], f"{num(G(ds, 'xgb_local', al).a_mean)} ± {num(G(ds, 'xgb_local', al).a_std)}",
           *(f"{num(r['diff'], sign=True)} {ci(r.ci_low, r.ci_high)}, p Holm {pv(r.p_holm)}"
             for c in ("xgb_local", "fedavg", "xgb_pooled") for r in [G(ds, c, al)]),
           f"{num(G(ds, 'xgb_local', al, 'fedxgb_600')['diff'], sign=True)}, p Holm {pv(G(ds, 'xgb_local', al, 'fedxgb_600').p_holm)}"]
          for ds in DS for al in ALPHAS]
assert all(G("ulb", c, al).p_holm < .05 and G("ulb", c, al)["diff"] > 0 for c in ("xgb_local", "fedavg") for al in ALPHAS)
assert all(G("sparkov", "fedavg", al).p_holm < .05 for al in ALPHAS)
assert G("sparkov", "xgb_local", 100.).p_holm < .05 and G("sparkov", "xgb_local", 1.).p_holm < .05 < G("sparkov", "xgb_local", .1).p_holm
assert G("ulb", "xgb_pooled", 100.).p_holm > .05

rng = lambda v, d=3: f"{num(min(v), d)}–{num(max(v), d)}"
e8, e8x = (pick(BE, dataset="ulb", alert_cost=2.5, comparator=c, system="eps8", alpha=1.) for c in ("mlp_local", "xgb_local"))

# ---------- I, J (cải thiện DP) ----------
TU, V3, J3 = rd("ext3_dp_tune"), rd("ext3_dp_compare"), rd("ext3_dp_lira_summary")
tune = TU.groupby(["optimizer", "lr"])[["val_last", "val_avg"]].mean()
assert tune.stack().idxmax() == ("sgd", 1.0, "val_last") and (tune.val_avg < tune.val_last).all()
EPS = (8, 4, 2)


def I(c, a, e, seeds=None):
    seeds = seeds or ("0-4" if c == "v2" else "0-9")
    return pick(V3, comparator=c, alpha=float(a), epsilon=e, seeds=seeds)


def J(g, a):
    return pick(J3, group=g, attack=a)


_e3 = rd("e3_v2_runs")
_e3 = _e3[(_e3.dp == True) & np.isclose(_e3.alpha, .1) & _e3.target_epsilon.isin(EPS)]  # noqa: E712
_r3 = rd("ext3_dp_runs")
_r3 = _r3[np.isclose(_r3.alpha, .1)]
low2, low3 = _e3.auprc.min(), _r3[_r3.seed < 5].test_last.min()
low3_new = _r3.test_last.min()
rows_i = [[AN[float(a)], e, f"{num(o.comp_mean)} → {num(o.v3_mean)}", f"{num(o['diff'], sign=True)} {ci(o.ci_low, o.ci_high)}", pv(o.p_holm),
           f"{num(m['diff'], sign=True)} {ci(m.ci_low, m.ci_high)}", pv(m.p_holm), f"{num(x['diff'], sign=True)} {ci(x.ci_low, x.ci_high)}",
           pv(x.p_holm), f"{num(k['diff'], sign=True)}", pv(k.p_holm)]
          for a in (1, .1) for e in EPS
          for o, m, x, k in [(I("v2", a, e), I("mlp_ep100", a, e), I("xgboost", a, e), I("mlp_ep100", a, e, "5-9"))]]
assert (V3[V3.comparator != "xgboost"].p_holm > .05).all() and int(V3.collapsed.sum()) == 0
assert all(I("xgboost", 1, e).p_holm < .05 and I("xgboost", 1, e)["diff"] < 0 and I("xgboost", .1, e).p_holm > .05 for e in EPS)
assert all((I("v2", a, e)["diff"] > 0) == ((a, e) != (1, 8)) for a in (1, .1) for e in EPS)
rows_j = [[GN[g], LN[a], num(r.auc_off), f"{num(r.auc_dp)} {ci(r.auc_dp_ci_low, r.auc_dp_ci_high, sign=False)}",
           f"{num(r['diff'], sign=True)} {ci(r.diff_ci_low, r.diff_ci_high)}", pv(r.diff_p), pv(r.diff_p_holm)]
          for g in GN for a in LN for r in [J(g, a)]]
assert J("fraud", "lira").diff_p_holm < .05 and J("fraud", "lira")["diff"] < 0 and J("fraud", "lira").auc_dp_ci_low > .5
assert J("fraud", "server_lira").diff_p_holm > .5 and J("fraud", "server_lira").auc_dp_ci_low > .55
assert J("legit", "server_lira")["diff"] < 0 and J("legit", "server_lira").diff_p < .05

DOC = f"""# Thí nghiệm bổ sung (A–J)

> Sinh bằng `python scripts/make_ext_report.py` từ `results/`; không sửa tay. Quy tắc được ghi trước khi chạy: [EXT_PROTOCOL.md](EXT_PROTOCOL.md) (A–C), [EXT_PROTOCOL_2.md](EXT_PROTOCOL_2.md) (D–G), [EXT_PROTOCOL_3.md](EXT_PROTOCOL_3.md) (H), [EXT_PROTOCOL_4.md](EXT_PROTOCOL_4.md) (I, J). Mọi so sánh đã đăng ký đều có trong báo cáo này, kể cả các kết quả bất lợi.

## Tóm tắt

**Làm mạnh kết luận cũ**

1. Với 10 hạt giống trên ULB, FedAvg hơn MLP local ở cả ba mức α (p Holm đều < 0,05). Bản 5 hạt giống chưa có ý nghĩa ở α = 0,1.
2. FedAvg hơn XGBoost local ở α = 100 ({num(xb[100.]['diff'], sign=True)}, p Holm {pv(xb[100.].p_holm)}) và α = 0,1 ({num(xb[.1]['diff'], sign=True)}, p Holm {pv(xb[.1].p_holm)}); ở α = 1 vẫn chưa (p Holm {pv(xb[1.].p_holm)}). Riêng 5 hạt giống mới cho hiệu cùng dấu nhưng tự nó chưa có ý nghĩa ở mức nào.
3. μ = 0,01 được chọn lại trên hạt giống tách riêng. FedProx hơn XGBoost local ở cả ba mức α, và 5 hạt giống mới tự nó cũng cho kết quả này. FedProx hơn FedAvg có ý nghĩa ở α = 1.
4. Đối chứng dương đạt: trên canary, tấn công loss phát hiện rò rỉ khi không DP (AUC {num(C('final', 'off').auc_mean)}), và DP đưa AUC xuống {num(C('final', '8').auc_mean)} (ε = 8), {num(C('final', '2').auc_mean)} (ε = 2). Clip-only không làm giảm có ý nghĩa. **Ngoại lệ:** với tấn công của máy chủ, kiểm định chính của phần H, mức giảm chưa đạt ý nghĩa (p Holm {pv(C('server', '8').diff_p_holm)}).

   Phần J xác nhận hướng này trên giao dịch thật cho kẻ tấn công chỉ thấy mô hình cuối: với ε = 8, LiRA trên nhóm gian lận giảm từ {num(J('fraud', 'lira').auc_off)} xuống {num(J('fraud', 'lira').auc_dp)} (p Holm {pv(J('fraud', 'lira').diff_p_holm)}, 5 cách chia).

**Làm yếu hoặc bác kết luận cũ**

5. **Mô hình không DP có rò rỉ thành viên trên giao dịch thật.** LiRA cho AUC {num(L('fraud', 'lira').auc_mean)} trên giao dịch gian lận và {num(L('legit', 'lira').auc_mean)} trên giao dịch hợp lệ, đều có ý nghĩa. Câu "không phát hiện rò rỉ" của E4 chỉ còn đúng cho tấn công loss trên mô hình cuối trong thiết lập của E4. Ở cách chia duy nhất có DP, ε = 8 gần như không làm yếu máy chủ + LiRA trên nhóm gian lận (AUC {num(L0('fraud', 'server_lira'))} → {num(L0('fraud', 'server_lira', '8'))}; chỉ mô tả). Phần J kiểm định điều này trên 5 cách chia với cấu hình DP mới và cho cùng kết quả: {num(J('fraud', 'server_lira').auc_off)} → {num(J('fraud', 'server_lira').auc_dp)}, p Holm {pv(J('fraud', 'server_lira').diff_p_holm)}. **Không được viết rằng DP bảo vệ giao dịch gian lận trước máy chủ.**
6. **XGBoost liên kết hơn FedAvg ở cả ba mức α trên cả hai bộ dữ liệu** ({num(min(G(d, 'fedavg', a)['diff'] for d in DS for a in ALPHAS), sign=True)} đến {num(max(G(d, 'fedavg', a)['diff'] for d in DS for a in ALPHAS), sign=True)} AUPRC). Khi không cần DP, MLP + FedAvg không phải lựa chọn tốt nhất cho dữ liệu này.
7. **Lợi ích AUPRC chưa chuyển thành lợi ích chi phí trên ULB.** Ở kiểm định chính không so sánh nào có ý nghĩa. Trên Sparkov, FedAvg còn tốn hơn XGBoost local ở α = 100 và 0,1.
8. **Trên Sparkov, FedProx cũng không hơn XGBoost local**, nên kết quả 2 và 3 không lặp lại ở bộ thứ hai.
9. Không mức ε hữu hạn nào có mức chi phí hòa vốn dương có ý nghĩa, ở cả bốn mức giá cảnh báo.
10. **Tinh chỉnh lại DP chưa đủ để FL có DP hơn tự train.** Cấu hình mới không ô nào hơn cấu hình cũ hay MLP local có ý nghĩa sau Holm. Ở α = 1 nó **kém XGBoost local có ý nghĩa** ở cả ba mức ε. Điểm được là ổn định hơn ở α = 0,1 (mô tả).

## A. Chọn lại μ của FedProx

AUPRC val gộp vòng cuối, trung bình hạt giống 97–99, α = 0,1: {'; '.join(f'μ = {num(m, 3).rstrip("0").rstrip(",")}: {num(v)}' for m, v in mu.items())}. Vẫn chọn μ = 0,01, nên giữ nguyên các lần chạy FedProx hạt giống 0–4. Nguồn: `results/ext_mu_tune.csv`.

## B. Mười hạt giống (ULB, min20, không DP)

Phân tích chính là 10 hạt giống. "Lặp lại" chỉ dùng hạt giống 5–9, chưa ai nhìn thấy khi viết quy tắc. CI t 95 % theo hạt giống; Holm qua 3 mức α trong mỗi so sánh.

{table(["So sánh", "α", "Hiệu, 10 hạt giống [CI 95 %]", "p Holm", "Hạt giống thắng", "Cặp thắng", "Hiệu, lặp lại (5–9)", "p Holm", "Hiệu, bản cũ (0–4)", "p Holm"], rows_b)}

- Mọi hiệu của phân tích lặp lại cùng dấu với phân tích chính.
- FedAvg − XGBoost local: phân tích chính chứa cả hạt giống 0–4 đã biết kết quả. Bằng chứng độc lập (5–9) cùng hướng nhưng chưa đủ mạnh. Khi viết bài phải nêu cả hai.
- Holm chỉ hiệu chỉnh trong từng so sánh, không qua cả năm so sánh.
- Test toàn cục vẫn chỉ có 95 ca gian lận; thêm hạt giống không khắc phục được điều đó.

Nguồn: `results/ext_fl_vs_local.csv`. E3, E5, E6 trên ULB vẫn dùng 5 hạt giống.

## C và H. Canary: đối chứng dương, ba mức kẻ tấn công

α = 1, cấu hình E3 v2, 500 canary (giao dịch hợp lệ bị lật nhãn) mỗi bên, 5 hạt giống, 1 epoch cục bộ (chạy thử hạt giống 97 đạt AUC 0,711 ≥ 0,60). Hiệu so với không DP, Holm qua ba mức.

{table(["Kẻ tấn công", "Mức", "AUC [CI 95 %]", "p so với 0,5", "TPR ở FPR 1 %", "Hiệu so với không DP [CI 95 %]", "p Holm", "ε thực nghiệm lớn nhất"], rows_c)}

- Kiểm định chính của phần C (tấn công loss trên mô hình cuối): đạt cả hai câu hỏi. Rò rỉ được phát hiện khi không DP, và ε = 8, ε = 2 làm giảm AUC có ý nghĩa.
- Kiểm định chính của phần H (tấn công `server`): **chỉ đạt một nửa.** Rò rỉ được phát hiện khi không DP (AUC {num(C('server', 'off').auc_mean)}), nhưng mức giảm nhờ DP chưa có ý nghĩa sau Holm (p Holm {pv(C('server', '8').diff_p_holm)} ở ε = 8, {pv(C('server', '2').diff_p_holm)} ở ε = 2). Tấn công này vốn yếu trên canary nên còn ít chỗ để giảm.
- Ở ε = 8, tấn công vẫn nhỉnh hơn đoán mò ({num(C('final', '8').auc_mean)}, CI trên 0,5): DP giảm mạnh chứ không xoá hết rò rỉ trên canary.
- Trái với dự đoán, điểm thô của `server` **yếu hơn** tấn công trên mô hình cuối ở canary. Thấy nhiều hơn không tự động giúp tấn công thô mạnh hơn.
- Vi phạm cận DP (Clopper–Pearson 95 %): 0 dòng, ở mọi mức tấn công.
- Canary là mẫu khó cố ý tạo ra. Kết quả cho biết tấn công và DP hoạt động; nó không đo mức rò rỉ của giao dịch thật. DP ở đây giảm rò rỉ chủ yếu nhờ nhiễu, vì clip-only không giảm có ý nghĩa.

Nguồn: `results/ext_canary_summary.csv`, `results/ext_canary_attacks_summary.csv`.

## D và H. LiRA trên giao dịch thật

ULB, α = 1, 300 vòng, 32 mô hình × 5 cách chia dữ liệu khi không DP. Đơn vị thống kê là cách chia (n = 5). ε = 8 chỉ chạy ở cách chia 0, nên phải so với cột không DP của đúng cách chia đó, và **chỉ mô tả**.

{table(["Nhóm", "Tấn công", "AUC không DP [CI 95 %]", "p Holm", "TPR ở FPR 1 %", "AUC không DP, cách chia 0", "AUC ε = 8, cách chia 0", "TPR ở FPR 1 %, ε = 8"], rows_d)}

- Kiểm định chính của D (LiRA) và H (`server` + LiRA) đều có ý nghĩa ở cả hai nhóm.
- Mức rò rỉ nhỏ: TPR ở FPR 1 % là {num(L('fraud', 'server_lira')['tpr_at_fpr_0.01_mean'] * 100, 1)} % (gian lận) và {num(L('legit', 'server_lira')['tpr_at_fpr_0.01_mean'] * 100, 1)} % (hợp lệ) với `server` + LiRA, so với 1 % khi đoán mò. Nhóm gian lận bị lộ nhiều hơn.
- Ngay cả tấn công loss cũng có ý nghĩa trên nhóm gian lận ở đây ({num(L('fraud', 'loss').auc_mean)}). E4 cho ước lượng gần như vậy (0,542) nhưng CI rộng; thiết kế này trung bình 32 mục tiêu mỗi cách chia nên chính xác hơn.
- Với ε = 8 (mô tả, không kiểm định), AUC của các tấn công nằm trong {rng(lira_dp)}. So cùng cách chia, năm trong sáu tấn công trên nhóm gian lận yếu đi; LiRA trên mô hình cuối từ {num(L0('fraud', 'lira'))} xuống {num(L0('fraud', 'lira', '8'))}.
- **Kết quả bất lợi:** máy chủ + LiRA trên nhóm gian lận gần như không đổi ({num(L0('fraud', 'server_lira'))} → {num(L0('fraud', 'server_lira', '8'))}). Dữ liệu này không cho thấy ε = 8 bảo vệ giao dịch gian lận trước máy chủ. Một cách chia chưa đủ để kết luận theo hướng nào; điều này không trái với cận DP, vì ε = 8 cho phép AUC cao hơn thế nhiều.
- Giới hạn: mỗi mô hình mục tiêu train trên một nửa dữ liệu, và kẻ tấn công biết phân phối lẫn cấu hình train.

Nguồn: `results/ext2_lira.csv`, `results/ext2_lira_summary.csv`.

## E. Chi phí nghiệp vụ

Tỉ lệ tiết kiệm = 1 − (tiền gian lận bỏ sót + 2,50 × số cảnh báo) / tổng tiền gian lận. Mức 2,50 lấy từ Bahnsen và cộng sự (2013), **không phải số đo của ngân hàng trong bài**. Kiểm định chính: mỗi ngân hàng chọn ngưỡng trên val của mình. Hai cột cuối là độ nhạy, trong đó FL chọn ngưỡng trên val gộp.

{table(["Bộ", "So sánh", "α", "FL", "Mốc", "Hiệu [CI 95 %]", "p Holm", "Hiệu, val gộp", "p Holm"], rows_e)}

- ULB: không so sánh nào có ý nghĩa ở kiểm định chính. Ở α = 0,1, một số ngân hàng chọn ngưỡng quá thấp từ val ít ca gian lận, nên chi phí dao động rất mạnh.
- Khi FL chọn ngưỡng trên val gộp, nhiều so sánh có ý nghĩa. Đây là độ nhạy, không thay kiểm định chính: mốc local không có val gộp, nên hai bên không dùng cùng lượng dữ liệu để chọn ngưỡng.
- Sparkov: FedAvg tốn hơn XGBoost local ở α = 100 và 0,1. XGBoost liên kết hơn MLP local ở mọi α nhưng không hơn XGBoost local.

**Chi phí riêng tư hòa vốn** (tiền tiết kiệm thêm nhờ FL có DP trên 10 000 giao dịch, hạt giống 0–4):

{table(["Bộ", "α", "Mức", "So với MLP local [CI 95 %]", "So với XGBoost local [CI 95 %]"], rows_be)}

Không ô ε hữu hạn nào có CI nằm trên 0, ở cả bốn mức giá cảnh báo (0/{len(fin)}). Ở ULB, α = 1, ε = 8, ước lượng là {num(e8.breakeven_mean, 0, True)} và {num(e8x.breakeven_mean, 0, True)} euro nhưng CI chứa 0. Trên Sparkov mọi ô đều âm có ý nghĩa: ngân hàng lỗ khi dùng FL có DP ngay cả khi rủi ro riêng tư không tốn gì.

Nguồn: `results/cost_compare.csv`, `results/cost_breakeven.csv`.

## F. Sparkov: E2, E4, E6

**E2.** μ = 0,01 lại được chọn trên hạt giống 97–99. FedProx 300 vòng, hạt giống 0–4:

{table(["So sánh", "α", "FL", "Mốc", "Hiệu [CI 95 %]", "p", "p Holm"], rows_f)}

FedProx hơn MLP local ở α = 100 và 1, nhưng không phát hiện được lợi ích có ý nghĩa thống kê so với XGBoost local hay FedAvg ở mức α nào.

**E4.** Tấn công loss trên checkpoint E3 Sparkov: không dòng nào khác 0,5 sau Holm, 0 vi phạm cận DP. Chưa chạy LiRA trên Sparkov, nên theo kết quả phần D không được viết "không rò rỉ".

**E6.** Số cặp tham gia, chi phí tuyến tính:

{table(["α", "k", "Mốc MLP local", "Mốc XGBoost local"], rows_e6)}

Không cặp nào chọn một ε hữu hạn, với cả hai mốc, mọi k và cả ba dạng chi phí. Trên ULB, DP còn được chọn ở k ≥ 0,1; kết quả đó không lặp lại trên Sparkov. E5 trên Sparkov không chạy (480 liên minh × 300 vòng), nên không có phần free-rider.

Nguồn: `results/ext2_sparkov_compare.csv`, `results/e4_sparkov_mia_summary.csv`, `results/e6_*_sparkov.csv`.

## G. XGBoost liên kết

Mỗi vòng mỗi ngân hàng dựng một cây, margin toàn cục cộng trung bình các cây theo số mẫu. Siêu tham số lấy nguyên từ XGBoost của E1, không tinh chỉnh. ULB 10 hạt giống, Sparkov 5.

{table(["Bộ", "α", "AUPRC", "− XGBoost local (chính)", "− FedAvg", "− XGBoost gộp dữ liệu", "Vòng 600 − XGBoost local"], rows_g)}

- Hơn XGBoost local ở 5/6 ô; ngoại lệ là Sparkov α = 0,1, nơi CI rất rộng.
- Ở ULB α = 100 không phân biệt được với XGBoost gộp dữ liệu; ở các ô còn lại thấp hơn.
- Dừng sớm theo val **gộp**, trong khi XGBoost local dừng sớm theo val của riêng ngân hàng. Bản vòng 600 không dùng val vẫn giữ kết luận.
- **Không có DP.** Cây gửi đi có thể lộ thông tin, nên đây là so sánh độ chính xác, không phải riêng tư.

Nguồn: `results/ext2_fedxgb.csv`, `results/ext2_fedxgb_compare.csv`.

## I. Tinh chỉnh lại DP

Cấu hình v3: mọi ngân hàng dùng chung tỉ lệ lấy mẫu q = 0,1, 100 vòng, C = 3, δ = 1e-6. Bộ tối ưu và lr chọn theo val gộp (α = 1, ε = 2, hạt giống 97–99). Đợt này được thiết kế **sau khi đã thấy kết quả v2**, nên là cải tiến có chủ đích, không phải thử nghiệm mù. **v2 vẫn là bản chính của bài**, vì E4, E6, canary và chi phí dùng mô hình v2.

**Tinh chỉnh.** AUPRC val, vòng cuối / trung bình 25 vòng cuối:

{table(["Bộ tối ưu", "lr", "Vòng cuối", "Trung bình 25 vòng"], [[o.upper() if o == "sgd" else "Adam", num(l, 3).rstrip("0").rstrip(","), num(r.val_last), num(r.val_avg)] for (o, l), r in tune.iterrows()])}

Chọn SGD, lr = 1, mô hình vòng cuối ({num(tune.val_last.max())}; ngưỡng đi tiếp 0,764; v2 đạt 0,754). Lấy trung bình mô hình không giúp ở ứng viên nào.

**Đánh giá.** Hai so sánh chính: với v2 (hạt giống 0–4) và với MLP local (hạt giống 0–9). Holm qua 6 ô trong mỗi so sánh.

{table(["α", "ε", "AUPRC, v2 → v3 (0–4)", "v3 − v2 [CI 95 %]", "p Holm", "v3 − MLP local [CI 95 %]", "p Holm", "v3 − XGBoost local [CI 95 %]", "p Holm", "v3 − MLP local (5–9)", "p Holm"], rows_i)}

- Không ô nào có v3 hơn v2 có ý nghĩa sau Holm, nên không được viết "v3 tốt hơn v2". Ở α = 1, ε = 8, v3 còn thấp hơn một chút.
- Mô tả: ở α = 0,1, AUPRC thấp nhất qua hạt giống 0–4 và ba mức ε là {num(low2)} với v2 và {num(low3)} với v3. v3 không có lần sụp nào trong 60 lần chạy, nhưng một hạt giống mới (9, ε = 2) chỉ đạt {num(low3_new)}.
- Không ô nào khác MLP local có ý nghĩa sau Holm. Gần nhất là α = 0,1, ε = 8: {num(I('mlp_ep100', .1, 8)['diff'], sign=True)}, hơn ở {I('mlp_ep100', .1, 8).seeds_won}/10 hạt giống, p Holm {pv(I('mlp_ep100', .1, 8).p_holm)}.
- **Kết quả bất lợi:** ở α = 1, v3 kém XGBoost local có ý nghĩa ở cả ba mức ε.
- E6 và vòng lặp tham gia dùng mô hình v2. Vòng lặp được chạy thêm với v3 như một phân tích bổ sung: ở α = 0,1, k = 0, liên minh cũng tan rã ở 28/30 cặp (hạt giống, ε) (`docs/E6_LOOP_V3_REPORT.md`).

Nguồn: `results/ext3_dp_tune.csv`, `results/ext3_dp_runs.csv`, `results/ext3_dp_compare.csv`.

## J. LiRA có DP trên năm cách chia

Cấu hình v3, ε = 8, α = 1, 32 mô hình × 5 cách chia, cùng mặt nạ với phần D. Đơn vị thống kê là cách chia (n = 5). Kiểm định chính là hai dòng có p Holm; các dòng khác là phụ, chưa hiệu chỉnh.

{table(["Nhóm", "Tấn công", "AUC không DP", "AUC ε = 8 [CI 95 %]", "Hiệu [CI 95 %]", "p", "p Holm"], rows_j)}

- **DP có tác dụng với kẻ tấn công chỉ thấy mô hình cuối:** LiRA trên nhóm gian lận giảm có ý nghĩa, dù chưa về 0,5 (CI vẫn trên 0,5).
- **Không phát hiện được tác dụng trước máy chủ trên nhóm gian lận:** hiệu {num(J('fraud', 'server_lira')['diff'], sign=True)}, CI hẹp quanh 0. Trên giao dịch hợp lệ, cùng tấn công này có yếu đi ({num(J('legit', 'server_lira').auc_off)} → {num(J('legit', 'server_lira').auc_dp)}; phụ).
- Điều này không trái với cận DP: ε = 8 cho phép AUC cao hơn thế nhiều.
- **Giới hạn:** mô hình không DP train 300 vòng, v3 train 100 vòng với SGD. Hiệu trả lời "cấu hình có DP rò rỉ ít hơn cấu hình không DP của bài hay không", **không tách được** tác dụng của nhiễu với tác dụng của cách train.

Nguồn: `results/ext3_dp_lira.csv`, `results/ext3_dp_lira_summary.csv`.

## Điểm lệch so với quy tắc và ghi chú khi chạy

- Mã XGBoost liên kết được viết lại cho nhanh sau khi 11/45 lần đã chạy xong. {{XGB_CHECK}}
- Các phần canary và LiRA có DP bị ngắt ngày 28/12 khi tắt máy và chạy tiếp ngày 29/12 với cùng mã và cấu hình; lần chạy dở được chạy lại từ đầu.
- Phần I bị dừng ngày 29/12 sau 31/60 lần chạy vì hết bộ nhớ ảo. 29 lần còn lại chạy với mỗi lần một tiến trình riêng và 6 tiến trình cùng lúc; 31 dòng đã lưu giữ nguyên. Thay đổi này chỉ ở cách chia tiến trình.
- Bốn file quy tắc không đổi từ lúc chốt (đối chiếu SHA-256 ngày 29/12).

## Tái tạo

```powershell
$env:PYTHONIOENCODING = "utf-8"
python src/run_ext.py --jobs 3        # A, B (FedProx), C
python src/run_ext2.py --jobs 6       # D, F (E2), G
python src/run_cost.py --jobs 4       # E
python src/run_ext3.py --jobs 6       # I, J
python src/report_ext.py
python src/report_ext2.py
python src/report_ext3.py
python scripts/make_ext_report.py
```

FedAvg và mốc local hạt giống 5–9: `run_e1.py` với `configs/e1_ext.yaml`, `configs/e1_local_ep100_ext.yaml`, `configs/e1_central_ext.yaml`. E4 và E6 trên Sparkov: `run_e4.py`, `run_e6.py` với `configs/e4_sparkov.yaml`, `configs/e6_sparkov.yaml`. Không đặt `OMP_NUM_THREADS`: XGBoost nhạy với số luồng.
"""

XGB_CHECK = "Ngày 29/12 đã chạy lại cả 11 lần đó bằng mã mới: AUPRC, vòng tốt nhất và vòng dừng trùng tuyệt đối với CSV."


if __name__ == "__main__":
    out = ROOT / "docs" / "EXT_REPORT.md"
    out.write_text(DOC.replace("{XGB_CHECK}", XGB_CHECK), encoding="utf-8", newline="\n")
    print(f"Ghi {out}: {len(DOC.splitlines())} dòng")
