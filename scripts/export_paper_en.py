"""English tables and figures for paper_en/, derived from the same code and CSV files as the Vietnamese ones.

    $env:PYTHONIOENCODING = "utf-8"
    python scripts/export_paper_en.py            # tables and figures
    python scripts/export_paper_en.py tables     # tables only

Tables: paper/tables/*.tex (written by export_tables.py) with labels translated and the decimal comma turned into a point.
Figures: paper_figures.py runs unchanged; Text.set_text is wrapped, so every label is translated as matplotlib writes it.
The script stops if a Vietnamese character is left anywhere, so a new label cannot slip through untranslated.
"""
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "paper_en"

TABLE = {
    "Tập trung (gộp dữ liệu 5 ngân hàng)": "Centralised (pooled data of 5 banks)", "Học liên kết, không DP": "Federated, no DP",
    "Tự train (trung bình 5 ngân hàng)": "Local (mean of 5 banks)", "Hồi quy logistic": "Logistic regression", "Mô hình": "Model",
    "FedAvg trọng số đều": "FedAvg, uniform weights", "MLP (mốc chính)": "MLP (main baseline)", "Chọn theo validation": "Chosen on validation",
    "Mốc tự train": "Local baseline", "Hiệu AUPRC": "AUPRC diff.", "Hiệu AUC": "AUC diff.", "Hạt giống thắng": "Seeds won", "Cặp có lợi": "Pairs gaining",
    "Validation gộp": "Pooled validation", "Test toàn cục": "Global test", "(được chọn)": "(chosen)",
    "XGBoost tự train": "local XGBoost", "MLP tự train": "local MLP", "Mức riêng tư": "Privacy level", "Tệ nhất": "Worst", "Sụp": "Fail",
    "Hiệu": "Diff.", "Có lợi": "Gain", "không DP": "no DP", "Không DP": "No DP", "chỉ cắt": "clip only", "tự train:": "local:",
    "Mẫu gian lận": "Fraud", "Mẫu hợp lệ": "Legitimate", "thực nghiệm": "empirical", "Hơn ngân hàng tốt nhất": "Gain over best bank",
    "Hệ số Gini": "Gini coefficient", "Hạng tử": "First", "đầu": "term", "Theo số mẫu": "By size", "MLP 100 epoch (mốc chính)": "MLP, 100 epochs (main)",
    "MLP 300 epoch": "MLP, 300 epochs", "FedAvg một ngân hàng": "Single-bank FedAvg", "MLP dừng sớm": "MLP, early stopping",
    "Dạng chi phí": "Cost form", "Dạng": "Form", "Tuyến tính": "Linear", "Bão hòa": "Saturating", "Còn tham gia": "Still participating", "Nhóm": "Group",
    "Lợi ích": "Gain", "Đóng góp": "Contribution", "Tự train": "Local", "Góp nhiều, lợi ít": "High c., low gain", "Còn lại": "Other",
    "(mô hình của E5)": r"(models of \S\ref{sec:e5})", "(mô hình của E3)": r"(models of \S\ref{sec:dpcost})", "vòng": "rounds",
    "Chỉ hạt giống mới": "New seeds only", "hạt giống": "seeds", "Mốc": "Baseline", "Kẻ tấn công": "Attacker", "Người ngoài": "Outsider",
    "Ngân hàng tham gia": "Participating bank", "Máy chủ": "Server", "Tấn công": "Attack", "Giao dịch gian lận": "Fraudulent transactions",
    "Giao dịch hợp lệ": "Legitimate transactions", "mô hình cuối": "final model", "So với v2": "Versus v2", "Trừ": "Minus",
}
FIGURE = {
    **{f"{m} {vi}": f"{en} {m}" for m in ("XGBoost", "MLP", "LR") for vi, en in (("tập trung", "centralised"), ("tự train", "local"))},
    "Hợp lệ": "Legitimate", "Gian lận": "Fraud", "hợp lệ": "legitimate", "gian lận": "fraud", "Ngân hàng": "Bank", "gộp 5 ngân hàng": "5 banks pooled",
    "Số giao dịch": "Transactions", "Tỉ lệ gian lận (%)": "Fraud rate (%)", "Tập trung": "Centralised", "tập trung": "centralised", "liên kết": "federated", "tự train": "local", "Liên kết": "Federated", "Tự train": "Local",
    "AUPRC trên test toàn cục": "AUPRC on the global test set", "Vòng": "Round", "Số ca gian lận trong train (thang log)": "Fraud cases in training data (log scale)",
    "AUPRC: FedAvg − tự train": "AUPRC: FedAvg − local", "chỉ\ncắt": "clip\nonly", "không\nDP": "no\nDP", "của mỗi ngân hàng": "of each bank",
    "MLP tự train": "local MLP", "Số mẫu train của ngân hàng (thang log)": "Training samples of the bank (log scale)", "Hệ số nhiễu σ (thang log)": "Noise multiplier σ (log scale)",
    "đoán mò": "random guessing", "AUC tấn công": "Attack AUC", "mẫu gian lận": "fraud samples", "không DP": "no DP", "cận DP": "DP bound",
    "chia theo số mẫu": "by data size", "chia đều (1/5)": "equal split (1/5)", "Tỉ trọng dữ liệu train của ngân hàng (thang log)": "Bank's share of training data (log scale)",
    "Tỉ trọng Shapley": "Shapley share", "Số ngân hàng trong liên minh |S|": "Banks in the coalition |S|", "Giá trị v(S) (AUPRC)": "Value v(S) (AUPRC)",
    "ε chung": "common ε", "Số cặp muốn tham gia": "Pairs willing to join", "Chi phí riêng tư tối đa k (AUPRC)": "Maximum privacy cost k (AUPRC)",
    "Tỉ lệ cặp còn tham gia": "Share of pairs still joining", "hỏi một lần": "asked once", "sau vòng lặp": "after the loop", "Chi phí riêng tư k (AUPRC)": "Privacy cost k (AUPRC)",
    "Số ngân hàng còn lại (trên 25)": "Banks remaining (of 25)", "chỉ cắt gradient": "clipping only", "cắt": "clip", "góp nhiều, lợi ít": "high contr., low gain", "còn lại": "other",
}


def translate(s: str, table: dict) -> str:
    s = unicodedata.normalize("NFC", s)
    for k in sorted(table, key=len, reverse=True):
        s = re.sub(rf"(?<!\w){re.escape(k)}(?!\w)", lambda _: table[k], s)
    return s


def check(s: str, where: str) -> None:
    left = {c for c in s if c.isalpha() and unicodedata.name(c, "").startswith("LATIN") and ord(c) > 127}
    if left:
        raise SystemExit(f"{where}: untranslated text in {s!r}")


def points(s: str) -> str:
    """Decimal comma -> point, and '; ' between the two ends of an interval -> ', '."""
    return re.sub(r"(?<=\d); (?=-?\d)", ", ", re.sub(r"(?<=\d),(?=\d)", ".", s))


def tables() -> int:
    out = OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "paper" / "tables").glob("*.tex"))
    for p in files:
        src = p.read_text(encoding="utf-8").splitlines()
        head = [ln.replace("% Nguồn:", "% Source:") for ln in src if ln.startswith("% Nguồn:")]
        body = [points(translate(ln, TABLE)).replace(r"$\varepsilon$ empirical", r"Empirical $\varepsilon$") for ln in src if not ln.startswith("%")]
        text = "\n".join(["% Generated by scripts/export_paper_en.py; do not edit.", *head, *body]) + "\n"
        for ln in text.splitlines():
            check(ln, p.name)
        (out / p.name).write_text(text, encoding="utf-8", newline="\n")
    return len(files)


def figures() -> int:
    import paper_figures as pf
    import paper_style as ps
    from matplotlib.text import Text

    original = Text.set_text

    def set_text(self, value):  # every label passes here, including tick labels rewritten on each draw
        return original(self, value if value is None else points(translate(str(value), FIGURE)))

    Text.set_text = set_text
    ps.apply_style()
    for name, f in pf.FIGURES.items():
        fig = f()
        fig.canvas.draw()
        for t in fig.findobj(Text):
            check(t.get_text(), name)
            if re.search(r"\d,\d", t.get_text()):
                raise SystemExit(f"{name}: decimal comma in {t.get_text()!r}")
        ps.save_fig(fig, name, OUT / "figures")
    return len(pf.FIGURES)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(tables(), "tables")
    if "tables" not in sys.argv[1:]:
        print(figures(), "figures")
