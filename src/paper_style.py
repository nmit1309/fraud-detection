"""Style chung cho hình trong bài báo: bề rộng cột, cỡ chữ, màu, dấu phẩy thập phân.

    from paper_style import ALPHA, COL1, COL2, alpha_label, apply_style, clean, save_fig

Mọi hình đưa vào bài đi qua file này, nên đổi khổ giấy hay cỡ chữ chỉ sửa ở đây rồi chạy lại scripts/paper_figures.py.
Màu theo alpha giữ như src/report_e2.py. Màu không đứng một mình: mỗi alpha, mỗi nhóm còn có marker và kiểu nét riêng,
nên hình vẫn đọc được khi in đen trắng. Hình không có tiêu đề bên trong; tiêu đề là caption trong LaTeX.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER_FIG = ROOT / "paper" / "figures"

# Bề rộng hình (inch): một cột và hai cột của mẫu PETS 2027 (acmart, sigconf). Đổi mẫu thì chỉ sửa ở đây.
COL1, COL2 = 3.337, 7.006

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

# alpha -> màu, marker (màu trùng report_e2.COLOR)
ALPHA = {100.0: {"color": "#257de0", "marker": "o"},
         1.0: {"color": "#f47230", "marker": "s"},
         0.1: {"color": "#00b894", "marker": "^"}}

# nhóm free-rider -> màu, marker, nét; khác hẳn màu của alpha để không đọc nhầm
GROUP_COLORS = {"free_rider": "#c2255c", "under_rewarded": "#5f3dc4", "other": MUTED}
GROUP = {"free_rider": {"color": GROUP_COLORS["free_rider"], "marker": "o", "ls": "-"},
         "under_rewarded": {"color": GROUP_COLORS["under_rewarded"], "marker": "D", "ls": "-"},
         "other": {"color": GROUP_COLORS["other"], "marker": "v", "ls": "--"}}
GROUP_LABEL = {"free_rider": "free-rider", "under_rewarded": "góp nhiều, lợi ít", "other": "còn lại"}


# hai dataset; năm ngân hàng (đậm -> nhạt, luôn kèm nhãn). Tránh dùng lại màu của alpha.
DATASET = {"ULB": {"color": "#0081a0", "marker": "o"}, "Sparkov": {"color": "#b07d00", "marker": "s"}}
BANK_COLORS = ["#343a40", "#646c74", "#949ca4", "#bfc5cb", "#e1e4e8"]


def vn(x, d=None) -> str:
    """Số viết theo kiểu Việt Nam: dấu phẩy thập phân, dấu trừ thật. d = số chữ số thập phân (None: ngắn nhất)."""
    s = f"{x:g}" if d is None else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def alpha_label(a) -> str:
    return f"α = {vn(float(a))}"


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.2,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "grid.color": GRID, "grid.linewidth": 0.6, "text.color": INK,
        "lines.linewidth": 1.5, "lines.markersize": 4.5, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.6,
        "errorbar.capsize": 2, "figure.constrained_layout.use": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,   # nhúng TrueType; nhiều nơi nộp bài từ chối font Type 3
    })


def clean(ax, grid="y", comma="xy") -> None:
    """Lưới mảnh theo một trục và nhãn trục dùng dấu phẩy thập phân."""
    ax.grid(axis=grid)
    fmt = FuncFormatter(lambda x, _: vn(round(x, 10)))
    if "y" in comma:
        ax.yaxis.set_major_formatter(fmt)
    if "x" in comma:
        ax.xaxis.set_major_formatter(fmt)


def panel(ax, letter, title) -> None:
    ax.set_title(f"({letter}) {title}", loc="left")


def save_fig(fig, name, out=None) -> list[Path]:
    """Ghi {name}.pdf (đưa vào LaTeX) và {name}.png (xem nhanh). Bề rộng file đúng bằng bề rộng đã đặt."""
    out = PAPER_FIG if out is None else Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.{ext}" for ext in ("pdf", "png")]
    for p in paths:  # bỏ ngày tạo để chạy lại ra file y hệt
        fig.savefig(p, dpi=300, metadata={"CreationDate": None} if p.suffix == ".pdf" else {"Software": None})
    plt.close(fig)
    return paths


def pdf_width(path) -> float:
    """Bề rộng trang của một hình PDF, tính bằng inch."""
    box = re.search(rb"/MediaBox\s*\[\s*([\d. ]+)\]", Path(path).read_bytes()).group(1).split()
    return float(box[2]) / 72
