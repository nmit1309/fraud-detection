# Tóm tắt phiên làm việc 28/12/2026: sửa bản thảo theo số liệu chạy lại

Nhánh `fix/e6-local-baseline`, commit gốc 6b64a73. Chưa commit, chưa push.

## 1. Yêu cầu và lựa chọn đã chốt

- Sửa trực tiếp bản thảo `.docx`, chạy lại kết quả để tạo lại số liệu và hình, không bịa số, báo cáo thay đổi.
- Mức chạy lại: tính lại mọi bảng và hình, train lại phần nhanh, kiểm tra mẫu phần chậm.
- Sửa bằng Track Changes, giữ một bản gốc; chèn đủ hình.

## 2. File tạo ra hoặc sửa

| File | Nội dung |
|---|---|
| `Ban-thao-bai-bao-den-31.12-5-1.docx` | Bản thảo đã sửa: 274 thay đổi, tác giả "Claude", 39 trang khi chấp nhận hết |
| `Ban-thao-bai-bao-den-31.12-5-1.goc.docx` | Bản trước khi sửa |
| `docs/MANUSCRIPT_CHANGES.md` | Từng chỗ cũ → mới, lý do, file CSV nguồn |
| `docs/SESSION_SUMMARY_2026-12-28.md` | File này |

`results/`, `figures/`, `checkpoints/`, `data/global_test_idx.npy` và mã trong repo không bị thay đổi.

## 3. Vì sao phải sửa

Bản thảo dùng mốc "tự train" là MLP dừng sớm. Mốc này có 5 ô sụp về AUPRC gần 0, nên lợi ích của FL trông lớn hơn thực tế. Repo đã chuyển sang MLP cục bộ 100 epoch cố định, luôn báo kèm XGBoost cục bộ; bản thảo chưa theo kịp.

## 4. Đã sửa gì trong bản thảo

| Mục | Thay đổi |
|---|---|
| 1.2, 2 | Thu hẹp kết luận: FL chỉ được chứng minh là hơn MLP cục bộ cùng kiến trúc |
| 4 | Tiền xử lý là phép biến đổi cố định, không phải mean/std gộp từ các ngân hàng |
| 6.1–6.3 | Số cục bộ mới; thêm XGBoost cục bộ và mốc chọn theo validation; bảng hiệu kèm CI, p, p Holm |
| 6.4 | Hiệu so với cục bộ, CI và số cặp mới cho FL có DP |
| 7.1–7.2 | Định nghĩa mốc cục bộ, nói rõ được chọn sau khi thấy lỗi; cập nhật danh sách hình, bảng |
| 7.3 | Tương quan âm giữa Shapley và lợi ích phần lớn do cách tính; leave-one-out chưa kết luận được |
| 7.4–7.4.1 | Bảng tham gia mới; bỏ kết luận "free-rider là ngân hàng nhỏ, tự train yếu" |
| 7.5 | Giữ số; thêm giới hạn E4 không có đối chứng dương |
| 7.6 | Số Sparkov mới, so sánh với XGBoost cục bộ |
| 8 | Viết lại cho khớp; mục 8.3 thay gợi ý đổi mốc v(∅), vì cách đó không đổi thứ hạng Shapley trong một hạt giống |
| 9 | Viết lại toàn bộ Limitations: 5 nhóm (9.1–9.5) và mục 9.6 Hướng khắc phục; mỗi ý nêu hạn chế, hệ quả và cách xử lý; thêm độ nhạy của XGBoost với số luồng; bỏ ghi chú nội bộ ở cuối |

Hình: chèn Hình 1–10 và 12. Hình 11a–d tạo lại giống từng pixel nên giữ nguyên.

### Số chính

| ULB, min20, 5 hạt giống | α = 100 | α = 1 | α = 0,1 |
|---|---|---|---|
| FedAvg − MLP cục bộ 100 epoch | +0,062 | +0,066 | +0,056 (CI chứa 0) |
| FedAvg − XGBoost cục bộ | +0,027 | +0,028 | +0,074 |
| p Holm (so với XGBoost cục bộ) | 0,197 | 0,243 | 0,129 |

- Bản cũ ghi FedAvg hơn MLP cục bộ 0,10–0,19.
- FL có DP: không mức ε hữu hạn nào hơn MLP cục bộ có ý nghĩa thống kê. Ở α = 1, ε = 8 chỉ hòa (+0,002).
- Sparkov, FedAvg 300 vòng − MLP cục bộ: +0,230 / +0,201 / +0,043 (bản cũ +0,280 / +0,248 / +0,100).

## 5. Chạy lại và đối chiếu

Chạy trong một bản sao riêng của repo.

| Phần | Cách làm | Kết quả |
|---|---|---|
| E1 ULB | Train lại 570 mô hình | Trùng |
| MLP cục bộ 100 và 300 epoch | Train lại 150 + 75 mô hình | Trùng |
| Mốc cục bộ chọn theo validation (ULB) | Train lại | Trùng |
| E5 | Train lại 480 liên minh | Trùng |
| E4 | Chạy lại toàn bộ tấn công trên checkpoint có sẵn | Trùng |
| E6 | Tính lại với 6 mốc cục bộ | Trùng |
| E2, E3 ULB | Train lại mẫu: 4 lần E2, 3 lần E3 có DP | Trùng |
| E2, E3 ULB còn lại; toàn bộ Sparkov | **Không train lại**, chỉ tính lại bảng và hình từ CSV gốc | Trùng |

"Trùng" nghĩa là lệch dưới 1,1e-7. Bộ test: 69/69 đạt.

**Một lần lệch, đã rõ nguyên nhân.** XGBoost lần đầu ra số khác vì biến môi trường `OMP_NUM_THREADS=1` ép xuống 1 luồng, trong khi config quy định 2. Chạy đúng 2 luồng thì trùng. Từ đó thấy XGBoost cục bộ nhạy với số luồng: trung bình min20 đổi 0,005–0,014 AUPRC, một ngân hàng riêng lẻ lệch tới 0,33. Kết luận không đổi.

**Kiểm tra file Word.** File hợp lệ, mọi thay đổi đều có dấu vết. Đã mở bằng Word và xem các trang có bảng, hình. Đã quét, không còn số cũ sót lại.

## 6. Nhóm cần quyết định

1. FedProx ở α = 1 hơn XGBoost cục bộ có ý nghĩa (+0,053, p Holm 0,037), nhưng μ được chọn trên hạt giống 0, cũng là hạt giống đánh giá. Xác nhận cách viết ở mục 6.2.
2. Hùng đọc lại mục 7.3–7.4.1.
3. Xác nhận mục 9 mới, nhất là thứ tự ưu tiên ở mục 9.6.
4. `CLAUDE.md` ghi FedAvg − XGBoost cục bộ ở α = 1 là +0,029; giá trị là 0,02847, nên sửa thành +0,028.
5. Trước khi nộp: thay PNG bằng PDF, thống nhất ngôn ngữ trong hình (Hình 11a–d là tiếng Anh).
6. Có đưa phần chỉnh trình bày hình (phụ lục bên dưới) vào mã của repo không.

## 7. Thí nghiệm có thể làm thêm để thu hẹp Limitations (chưa chạy)

Phần câu chữ đã sửa trong bản thảo. Các thí nghiệm dưới đây chưa chạy; mục 9.6 của bài ghi chúng là hướng khắc phục.

Nên làm có chọn lọc, trước mốc khoá mã 03/01/2027. Mục đích là làm chắc các kết luận đang có, không phải tìm kết quả đẹp hơn. Với mỗi việc: ghi quy tắc trước khi chạy và báo kết quả dù theo hướng nào.

**Nên làm**

| Việc | Giới hạn được xử lý | Cách làm |
|---|---|---|
| Chọn lại μ của FedProx trên hạt giống 97–99 | μ chọn trên hạt giống đánh giá | Cùng lưới μ, chọn theo val vòng cuối. Nếu ra μ khác 0,01 thì chạy lại FedProx trên hạt giống đánh giá |
| Đối chứng dương cho E4 | Chưa biết tấn công có phát hiện được rò rỉ khi có rò rỉ thật không | Train một mô hình cố ý quá khớp, không DP, rồi chạy cùng tấn công |
| Thêm hạt giống 5–9 cho phần không DP (FedAvg, FedProx, MLP và XGBoost cục bộ) | 5 hạt giống, CI rộng | Chốt trước là 10 hạt giống, dừng ở đó, báo cả kết quả 5 và 10. Không khắc phục được việc test chỉ có 95 ca gian lận |

**Giữ là giới hạn hoặc hướng phát triển**

- Dữ liệu ngân hàng thật; DP mức khách hàng; LiRA hoặc shadow model; DP cho FedProx; E2 và E4–E6 trên Sparkov; Shapley có DP; ngân hàng rời liên minh hoặc chọn ε riêng.

**Không nên làm**

- Đổi mốc cục bộ thêm lần nữa, hoặc tinh chỉnh lại DP, sau khi đã thấy kết quả test. Việc này tạo thêm một bậc tự do của người nghiên cứu.

## Phụ lục. Chỉnh trình bày hình trong bản sao, chưa có trong mã của repo

Dữ liệu trong hình không đổi. Thiếu bản vá này, chạy lại `report_e3.py` và `report_e4.py` sẽ cho hình có bố cục khác hình trong bản thảo.

```diff
diff --git a/src/report_e3.py b/src/report_e3.py
index e6b5ecc..b7ad806 100644
--- a/src/report_e3.py
+++ b/src/report_e3.py
@@ -191,10 +191,11 @@ def eps_plot(sm, col, ylabel, name, title, refs, out_fig):
     if (sm["mode"] == "off_same_cfg").any():
         ax.plot([], [], marker="D", ms=4, mfc="white", color=MUTED, ls="none",
                 label="off cùng (rounds, lr) với DP")
-    for label, y, color, ls in refs:
+    prev = np.inf
+    for label, y, color, ls in sorted(refs, key=lambda r: -r[1]):  # nhãn ở lề phải, giãn dòng để không chồng nhau
         ax.axhline(y, color=color, lw=1, ls=ls)
-        ax.annotate(label, (0.42, y), xytext=(0, -3), textcoords="offset points", fontsize=7.5,
-                    color=color, va="top")
+        prev = min(y, prev - 0.055)
+        ax.annotate(label, (46, prev), fontsize=7.5, color=color, va="center", ha="left", annotation_clip=False)
     ax.set_xscale("log")
     ax.set_xticks(EPS[::-1] + [16, 32])
     ax.set_xticklabels([f"{e:g}" for e in EPS[::-1]] + ["clip\nonly", "off\n(∞)"])
@@ -203,8 +204,8 @@ def eps_plot(sm, col, ylabel, name, title, refs, out_fig):
     style(ax)
     ax.set_xlabel(f"ε (mỗi ngân hàng, δ = {DELTA})", color=INK)
     ax.set_ylabel(ylabel, color=INK)
-    ax.set_title(title, fontsize=10, color=INK)
-    ax.legend(frameon=False, fontsize=8, loc="lower right")
+    ax.set_title(title.split(": ", 1)[-1], fontsize=10, color=INK)
+    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)
     out_fig.mkdir(exist_ok=True)
     for ext in ("pdf", "png"):
         fig.savefig(out_fig / f"{name}.{ext}", dpi=200, bbox_inches="tight")
diff --git a/src/report_e4.py b/src/report_e4.py
index 08ea33d..ed5b034 100644
--- a/src/report_e4.py
+++ b/src/report_e4.py
@@ -135,7 +135,7 @@ def fig_eps_auc(sm, out_fig):
         style(ax)
     axes[0].set_ylabel("AUC tấn công (ngưỡng loss, gộp 5 ngân hàng)", color=INK)
     axes[0].legend(frameon=False, fontsize=8, loc="upper right")
-    fig.suptitle("Hình 1. AUC tấn công membership inference theo ε (mean ± std qua 5 seed)", fontsize=11, color=INK)
+    fig.suptitle("AUC tấn công membership inference theo ε (mean ± std qua 5 seed)", fontsize=11, color=INK)
     fig.tight_layout()
     save(fig, out_fig, "e4_eps_auc")
 
@@ -159,7 +159,7 @@ def fig_tradeoff(t, out_fig):
         style(ax)
     axes[0].set_ylabel("AUPRC trên test toàn cục (E3 v2, vòng cuối)", color=INK)
     axes[0].legend(frameon=False, fontsize=8, loc="lower right")
-    fig.suptitle("Hình 2. Đánh đổi tiện ích – riêng tư (mean ± std qua 5 seed)", fontsize=11, color=INK)
+    fig.suptitle("Đánh đổi tiện ích – riêng tư (mean ± std qua 5 seed)", fontsize=11, color=INK)
     fig.tight_layout()
     save(fig, out_fig, "e4_tradeoff")
 
```
