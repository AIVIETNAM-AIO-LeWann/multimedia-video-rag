# Sàng lọc bộ đề sơ tuyển AIC 2026 cho hệ chỉ dùng visual

> **Cập nhật 2026-10-04:** bộ đánh giá dùng **mọi câu KIS và QA (86 câu), không lọc theo nội dung**,
> với bản dịch v3 đầy đủ và sát nghĩa (`artifacts/eval/aic2026-queries-v3.csv` giữ cả 91 câu; bảng gán
> nhãn có 86 câu, chia 30% dev theo task). Phạm vi chỉ gồm KIS và QA, nên 5 câu TRAKE không được gán
> nhãn. Kết luận sàng lọc bên dưới chỉ còn dùng làm **thẻ phân tích** (ví dụ đo hệ visual-only thất
> bại thế nào ở câu `read_text`), không dùng để loại câu.

Nguồn: 91 câu của ba vòng sơ tuyển (SOTUYEN1: 25, SOTUYEN2: 30, SOTUYEN3: 36). File trong zip SOTUYEN3 cũng đặt tên `query-p2-*`, nên mã của vòng 3 được đổi thành `p3-*`; tên file gốc nằm ở cột `source_file`. Nội dung câu hỏi là dữ liệu của BTC nên chỉ lưu trong `artifacts/eval/` (không commit):

- `aic2026-sotuyen-catalog.csv`: cả 91 câu, gồm câu gốc, kết luận sàng lọc, lý do, thẻ, câu tiếng Anh và chi tiết đã bỏ;
- `aic2026-labeling-sheet.csv`: 74 câu KIS và QA thuộc `core` và `hard`, theo định dạng của `retrieval/evaluation.py`; còn phải điền `video_id` và `events`. Cột `in_scope` của catalog là `no` với 5 câu TRAKE.

**Phạm vi (quyết định 2026-10-04): chỉ KIS và QA.** Hai paper xuất phát không làm TRAKE, nên 5 câu TRAKE (p1-16, p2-8, p2-21, p3-21, p3-34) nằm trong catalog nhưng không có trong bảng gán nhãn và không được đánh giá. Các con số bên dưới vẫn tính cả chúng; trong phạm vi còn **58 câu `core` (KIS 46, QA 12)** và **16 câu `hard` (KIS 10, QA 6)**.

Sàng lọc làm trước khi chạy hệ thống và không dựa vào kết quả tìm kiếm. Câu tiếng Anh do Claude dịch tay (phiên bản ghi ở cột `query_version`); cần một người rà lại trước khi dùng làm kết quả chính thức.

Bản dịch v2 (2026-10-02) giữ đúng và đủ ý đề gốc: không thêm hay đoán chi tiết, chỗ đề mơ hồ thì bản dịch cũng mơ hồ như vậy. 15 câu sửa so với v1 có ghi chú ở cột `translation_notes`. Mỗi câu có hai bản:

- `query_en`: bản đem đi tìm, bỏ chi tiết không nhìn thấy được trong khung hình (ghi ở `dropped_details`);
- `query_en_full`: bản dịch đầy đủ mọi chi tiết của đề, dùng để so sánh việc lược chi tiết có giúp ích hay không.

## Tiêu chí

Hệ thống chỉ có embedding ảnh của keyframe (SigLIP 2, BEiT-3; khoảng 1,5 s một keyframe) và nhận câu tiếng Anh. "Làm được" nghĩa là **thông tin dùng để xác định khoảnh khắc nhìn thấy được trong khung hình và diễn đạt được bằng lời**. Nó không bảo đảm encoder sẽ tìm ra: đo điều đó là việc của thực nghiệm.

| Kết luận | Ý nghĩa |
|---|---|
| `core` | Xác định được bằng hình ảnh, có chi tiết đủ đặc trưng: bối cảnh, người, trang phục, vật thể, màu sắc, số lượng, vị trí, hành động, thứ tự cảnh |
| `hard` | Về nguyên tắc là visual nhưng chưa chắc: khoảnh khắc ngắn hơn khoảng cách giữa hai keyframe, bố cục slide/sơ đồ, mô tả mơ hồ hoặc quá chung, ngữ nghĩa phải suy từ câu chuyện, hay phải dựa vào chữ mới phân biệt được |
| `exclude` | Phải đọc chữ, nghe lời nói, chỉ mô tả chuyển động máy quay, mô tả quá thiếu, hoặc trùng câu khác |

Chi tiết không kiểm chứng được bằng hình (địa danh, quốc tịch, tên trên biển, âm thanh, chuyển động máy quay, đếm số lần hành động lặp lại, định lượng) được **bỏ khỏi câu tiếng Anh** và ghi ở cột `dropped_details`. Câu vẫn được giữ nếu phần còn lại đủ xác định cảnh. Với QA, chỉ phần mô tả được đem đi tìm; câu hỏi nằm ở `question_en`. `answer_visual` cho biết đáp án có suy ra được chỉ bằng nhìn hình hay không (đếm, nhận dạng). Đáp án cần đọc chữ hoặc nghe lời thì hệ thống chỉ tìm được khoảnh khắc, không tự trả lời được. TRAKE giữ các sự kiện của BTC ở `events_en`.

## Kết quả

- **core: 60** (KIS 46, QA 12, TRAKE 2)
- **hard: 19** (KIS 10, QA 6, TRAKE 3)
- **exclude: 12** (KIS 9, QA 3, TRAKE 0)

`core`: p1-1, p1-2, p1-3, p1-4, p1-5, p1-6, p1-7, p1-8, p1-9, p1-10, p1-11, p1-12, p1-13, p1-17, p1-18, p1-19, p1-20, p1-21, p1-24, p1-25, p2-2, p2-4, p2-5, p2-6, p2-7, p2-8, p2-9, p2-10, p2-11, p2-12, p2-13, p2-14, p2-16, p2-21, p2-22, p2-24, p2-25, p2-26, p2-28, p2-29, p2-30, p3-1, p3-2, p3-9, p3-10, p3-12, p3-13, p3-14, p3-18, p3-19, p3-22, p3-23, p3-27, p3-28, p3-29, p3-30, p3-31, p3-32, p3-33, p3-36.

- QA trong `core` có đáp án nhìn được bằng hình: p2-9, p2-12, p2-28, p2-30, p3-27. Đáp án cần đọc chữ hoặc nghe lời (chỉ đánh giá phần tìm khoảnh khắc): p1-3, p1-9, p1-17, p2-7, p2-29, p3-14, p3-18.
- Cấu trúc trong `core`: 36 câu chuỗi cảnh có thứ tự, 22 câu một cảnh, 2 câu TRAKE.
- Chủ đề trong `core`: nấu ăn 18, đua xe đạp 6, múa lân 2, bài giảng 2, khác 32. Các câu cùng chủ đề là hard negative của nhau.

| Kết luận | Lý do | Câu |
|---|---|---|
| exclude | `camera_motion_underspecified` | p2-15 |
| exclude | `duplicate` | p1-14 |
| exclude | `read_text` | p1-22, p2-17, p2-18, p2-20, p2-23, p3-4, p3-6, p3-35 |
| exclude | `underspecified` | p3-7, p3-17 |
| hard | `ambiguous_query` | p2-3 |
| hard | `answer_spans_range` | p2-27 |
| hard | `fine_temporal` | p1-16, p3-21, p3-34 |
| hard | `generic_low_distinctiveness` | p3-3, p3-24, p3-25 |
| hard | `graphic_layout` | p1-23, p3-20, p3-26 |
| hard | `narrative_semantics` | p2-1, p2-19 |
| hard | `underspecified_without_text` | p1-15, p3-5, p3-8 |
| hard | `vague_references` | p3-11, p3-15, p3-16 |

## Chia dev/test

Khoảng 30% câu của mỗi nhóm (kết luận × task) vào `dev`, chọn theo thứ tự SHA-256 của `query_id` để tái lập được; phần còn lại vào `test`. Chỉ chỉnh tham số trên `dev`.

## Độ dài câu

Đếm bằng tokenizer SigLIP 2 (revision `dd658fa…`) trên 79 câu tiếng Anh: trung vị 43 token, lớn nhất 104; **11/79 câu vượt 64 token** và bị cắt khi encode (8/46 câu chuỗi cảnh, 3/28 câu một cảnh, 0/5 TRAKE).
