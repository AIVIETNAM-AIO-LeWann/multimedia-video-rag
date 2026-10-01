# Trạng thái dự án

## Hướng nghiên cứu

Text-to-video moment retrieval trên 873 video AIC 2026 (335.477 keyframe), chỉ dùng hai
image embedding SigLIP 2 và BEiT-3, câu truy vấn tiếng Anh. Phần nghiên cứu đang được
bắt đầu lại từ đầu; các thử nghiệm, bộ câu đánh giá và khảo sát trước đó đã được gỡ khỏi
repository (vẫn còn trong lịch sử git).

## Dữ liệu đã có

| Thành phần | Dataset Hugging Face | Tình trạng |
|---|---|---|
| Keyframe | `aqpahm/aic2026-keyframes-transnetv2` | Đủ 873 video |
| SigLIP 2 | `aqpahm/aic2026-visual-siglip2-so400m` | Đủ |
| BEiT-3 | `aqpahm/aic2026-visual-beit3-large-coco-retrieval` | Đủ |

## Đang có trong repository

- Index cục bộ: FAISS inner product chính xác cho từng encoder, SQLite cho metadata
  keyframe; chấm điểm toàn kho bằng tích ma trận FP16 (khoảng 0,1 giây mỗi encoder).
- Web UI cục bộ: fusion RRF hoặc max-norm, xem keyframe lân cận, ghi nhãn đáp án.
- Notebook server encode câu truy vấn trên Colab.

## Chưa có

- Bộ câu truy vấn đánh giá và ground truth.
- Mọi lựa chọn phương pháp (fusion, kỹ thuật truy vấn, tìm theo thời gian).
