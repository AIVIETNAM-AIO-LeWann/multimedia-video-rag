# Retrieval: index và web UI

> **Trạng thái:** mã thử nghiệm cho nghiên cứu, chỉ dùng hai image embedding SigLIP 2 và
> BEiT-3. Mọi cấu hình dưới đây chưa phải quyết định kiến trúc.

## 1. Chuẩn bị

```powershell
uv sync --extra dev --extra retrieval
$env:HF_TOKEN = "<token đọc các dataset aqpahm/aic2026-*>"
uv run python scripts/build_retrieval_index.py --output-dir indexes/dev
uv run python scripts/download_keyframes.py --workers 8      # ảnh để xem, ~51 GB
```

`build_retrieval_index.py` tải parquet, safetensors và marker của keyframe, SigLIP 2 và
BEiT-3 (không tải ảnh) vào `data/hf/`, ghim mỗi dataset theo commit và ghi tiến độ vào
`data/hf/sources.json` để chạy lại không tải lại phần đã xong. Build dừng nếu thiếu
marker hoặc lệch `frame_uid`; index chỉ được đổi tên từ `.partial` khi xong. Cấu trúc
index: `docs/data-contracts.md`.

`download_keyframes.py` tải `keyframes.tar` của mọi video đúng revision trong manifest và
chạy lại được khi bị ngắt. Không cài `hf_xet`: khi thử, tải qua Xet chậm hơn khoảng 5 lần
so với HTTP thường.

## 2. Encode câu truy vấn trên Colab

Máy local không tải model. Mở `notebooks/retrieval/query-encoder-server.ipynb` trên Colab
(GPU), tải lên `indexes/dev/manifest.json`, Run all. Notebook nạp text encoder SigLIP 2 và
BEiT-3 đúng revision trong manifest, mở API `/encode` qua Cloudflare quick tunnel và in ra
`ENCODER_URL` cùng `ENCODER_KEY` (sinh ngẫu nhiên mỗi phiên). Xoá output trước khi lưu
notebook.

Cả hai encoder nhận câu tiếng Anh: SigLIP 2 viết thường, pad đủ 64 token; BEiT-3 giữ
hoa/thường, tối đa 64 token. Phần sau token thứ 64 bị bỏ qua.

## 3. Web UI

```powershell
$env:ENCODER_KEY = "<key>"
uv run python scripts/serve_ui.py --encoder-url <ENCODER_URL>
```

Mở `http://127.0.0.1:8800`.

- Mỗi encoder lấy top 1.000 keyframe; mọi ứng viên trong hợp hai tập được chấm bằng
  **cả hai** encoder, rồi fusion theo `rrf` (w/(60 + hạng)), `max-norm` (điểm chia cho
  điểm cao nhất của mỗi model) hoặc một encoder. Trọng số SigLIP 2 chỉnh trên UI; mặc
  định giữ một keyframe mỗi shot.
- Toàn kho được chấm bằng tích ma trận–vector trên bản FP16 của vector trong index
  (torch, khoảng 0,1 giây mỗi encoder trên CPU; không có torch thì numpy, khoảng 3 giây;
  FAISS bản pip không có AVX2 mất khoảng 1,5 giây). Lần đầu giải nén vector từ FAISS và
  cache vào `artifacts/cache/<index>/` (~1,5 GB).
- Ảnh đọc thẳng từ `keyframes.tar` theo offset. Bấm một kết quả để xem keyframe lân cận;
  "Đánh dấu là đáp án" ghi vào `artifacts/labels/labels.csv`.
- Server chỉ nghe `127.0.0.1` và chỉ dùng thư viện chuẩn Python; client từ chối encoder
  có model/revision khác với index.
