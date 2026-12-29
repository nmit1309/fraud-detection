# Trạng thái các thí nghiệm bổ sung: XONG ngày 29/12/2026

Nhánh `feat/limitations-ext`. Quy tắc đã chốt, KHÔNG sửa: `docs/EXT_PROTOCOL.md` (A–C), `EXT_PROTOCOL_2.md` (D–G), `EXT_PROTOCOL_3.md` (H), `EXT_PROTOCOL_4.md` (I, J).

| Việc | Trạng thái |
|---|---|
| Các phần A–H | Đủ, gồm canary 20/20 và LiRA có DP 32/32 |
| Phần I, J (cải thiện DP) | Đủ: tinh chỉnh 18/18, đánh giá 60/60, LiRA 160/160 |
| Báo cáo | `docs/EXT_REPORT.md`, sinh bằng `python scripts/make_ext_report.py` |
| Test | Toàn bộ `python -m pytest -q` đạt ngày 29/12, sau khi merge phần của Hùng |
| Bản thảo | Đã sửa bằng Track Changes, nhật ký ở `docs/MANUSCRIPT_CHANGES.md` |
| Bản LaTeX (`paper/`) | Đã thêm `06i-bo-sung`, `11b-phu-luc-bo-sung`, 6 bảng `ext_*`; chưa biên dịch |
| `LIMITATIONS.md`, `docs/E4_REPORT.md` | Đã cập nhật |

## Còn lại (cần nhóm quyết định)

Xem "Điểm nhóm cần quyết định" trong `docs/MANUSCRIPT_CHANGES.md`. `CLAUDE.md` đã cập nhật; câu kết luận chính trong đó chờ nhóm chốt. Khoá mã (tag v1.0): 03/01/2027.

## Sinh lại bản thảo

Trong `checkpoints/session_backup_2026-12-28/` (không commit; cần Python có `lxml` và Pillow). Lệnh ghi ra file mới, không đè lên bản nhóm đang sửa:

```powershell
$env:PYTHONIOENCODING = "utf-8"
python patch_edits3.py
python patch_edits4.py
python edits4.py ../../results figures goc.docx d4.docx
python make_changes.py d4.docx.log.json ../../docs/MANUSCRIPT_CHANGES.md
```
