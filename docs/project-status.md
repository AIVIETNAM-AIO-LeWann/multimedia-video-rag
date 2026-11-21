# Trạng thái dự án

## Hướng nghiên cứu

Text-to-video moment retrieval trên 873 video AIC 2026 (335.477 keyframe), chỉ dùng hai
image embedding SigLIP 2 và BEiT-3, câu truy vấn tiếng Anh. Phạm vi: **KIS và QA**. Hướng hiện tại: **kế thừa bộ khung
của hai paper xuất phát** (arXiv 2504.08384, 2504.09298), dựng lại trung thực và đo trước, rồi thay
từng heuristic bằng cơ chế có cơ sở toán học và đo được. Nền tảng: `docs/research/foundations.md`;
kế hoạch kiến trúc v2 (đã duyệt, đang ở giai đoạn 1): `docs/plans/architecture-v2.md`. Phương pháp CEA thử trước đó
đã được gỡ.

## Dữ liệu đã có

| Thành phần | Dataset Hugging Face | Tình trạng |
|---|---|---|
| Keyframe | `aqpahm/aic2026-keyframes-transnetv2` | Đủ 873 video |
| SigLIP 2 | `aqpahm/aic2026-visual-siglip2-so400m` | Đủ |
| BEiT-3 | `aqpahm/aic2026-visual-beit3-large-coco-retrieval` | Đủ |

## Đang có trong repository

- Index cục bộ: FAISS inner product chính xác cho từng encoder, SQLite cho metadata
  keyframe; chấm điểm toàn kho bằng tích ma trận FP16 (khoảng 0,1 giây mỗi encoder).
- Baseline dựng lại hai paper (`retrieval/baselines.py`): một encoder, RRF, max-norm; arXiv:2504.08384
  (ensemble, rerank láng giềng ±1/2/3 keyframe); 2504.09298 (SuperGlobal hai bản: đúng paper và đúng
  mã chính thức). Tìm theo thời gian (`retrieval/temporal.py`): dual-query (2504.08384), ABTS
  (2504.09298), shot của frame mốc.
- Đánh giá và phân tích: `scripts/evaluate_retrieval.py` (R@k, V@k mức video, MRR, điểm AIC),
  `scripts/evaluate_temporal.py` (IoU, sai số đầu/cuối), `scripts/analyze_results.py` (kiểm định cặp,
  bootstrap theo video, Holm, theo thẻ), `scripts/analyze_encoders.py` (ρ, δ, oracle giữa hai encoder).
- Module dùng lại cho v2: chuẩn hoá theo toàn kho và thống kê hub (`retrieval/calibration.py`,
  `scripts/build_hub_stats.py`), quy hoạch động căn chuỗi đã đối chiếu vét cạn
  (`retrieval/alignment.py`), phân tích câu và tách sự kiện (`retrieval/query_structure.py`).
- Kiến trúc v2 bản thử nghiệm (`retrieval/pipeline.py`, `retrieval/methods.py`): `v2-z` (z toàn kho
  rồi cộng, một keyframe mỗi shot), `v2-moment` (khoảnh khắc là dãy shot vượt mức nhiễu kỳ vọng),
  `v2-parts` (căn các cảnh theo thứ tự), `v2-prf` (thêm phản hồi giả trong không gian điểm, có cổng),
  `v2-llm` (cảnh do Gemini tách, đọc từ cache; `retrieval/llm_structure.py`,
  `scripts/structure_queries.py`). Chưa có kết quả đánh giá.
- Web UI cục bộ: mọi phương pháp; xem keyframe lân cận; gán nhãn theo câu đánh giá, ghi phương pháp;
  so sánh mù hai phương pháp, ghi phiếu và tổng hợp bằng `scripts/analyze_votes.py`.
- Hệ thống demo (kế hoạch: `docs/plans/system-build-plan.md`; cách chạy: `docs/demo.md`):
  - cache vector câu ra file (`--query-cache`) và chế độ `--offline`, tìm được không cần Colab với các
    câu đã encode;
  - `/api/search` trả khoảnh khắc (đầu/cuối, các cảnh khớp, PRF có chạy), `encode_ms` đo thật, trọng số
    SigLIP 2 áp dụng cho cả `v2-*`;
  - `/api/similar`: tìm khoảnh khắc giống một keyframe, dùng vector đã lưu, không cần encoder;
  - giao diện demo thiết kế lại (2026-11-21): chỉ còn một chế độ, chế độ Nghiên cứu đã bỏ khỏi giao diện
    (server và script gán nhãn, so sánh mù vẫn còn); xem `docs/demo.md`;
  - các mục còn thiếu của kế hoạch v2 đã cài (xem ghi chú ở `docs/plans/architecture-v2.md`): số hạng
    tương phản (khối [2]), cửa sổ W_max và biến thể "tiến" (khối [3]), tinh chỉnh ranh giới (khối [6]),
    tìm quanh frame mốc `/api/anchor` và feedback Bayes `/api/feedback` (khối [7]); gom trong hai phương
    pháp `v2-full`, `v2-forward`. Giá trị mặc định chưa chỉnh trên dữ liệu;
  - `/api/search_image` và nút "Tải ảnh lên" (hoặc Ctrl+V): tìm khoảnh khắc giống một ảnh ngoài kho;
    notebook encoder có thêm `/encode_image`, `scripts/check_image_encoder.py` so vector server với
    vector đã lưu trong index;
  - `scripts/smoke_demo.py`: kiểm tra vận hành (không đánh giá chất lượng).
- Bộ câu đánh giá: 86 câu KIS và QA của đề sơ tuyển (65 KIS, 21 QA), bản dịch v3; kết luận sàng lọc
  cũ chỉ còn là thẻ phân tích (`docs/evaluation/query-selection.md`).
- Notebook server encode câu truy vấn trên Colab.

## Chưa có

- Ground truth đủ cho bộ câu đánh giá (đang gán nhãn bằng UI).
- Kết quả đánh giá: chưa chạy baseline nào trên dữ liệu có nhãn.
- Kết quả giai đoạn 1 trên dữ liệu thật: cần nhãn dev và server encoder để chạy.
- Phiếu so sánh mù và kết quả của các phương pháp v2 trên dữ liệu thật.
- Rerank Qwen3-VL-4B-Instruct (khối [5]): **ngoài phạm vi đồ án** (VLM đọc pixel, vượt phạm vi hai
  image embedding). Ranh giới khoảnh khắc (khối [6]) và lớp tương tác (khối [7]: ảnh-sang-ảnh, chọn
  mốc, feedback) đã có.
- Đánh giá định lượng: không làm trong đồ án này (xem `docs/plans/system-build-plan.md`); các script
  đánh giá và so sánh mù vẫn giữ trong repository.
- Tải ảnh ngoài lên làm truy vấn: đã cài đặt và kiểm thử với encoder giả; **chưa chạy với model thật trên
  Colab**, nên chưa biết cosine so với vector index (cần `scripts/check_image_encoder.py`).
