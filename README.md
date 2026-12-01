# Multimedia Video RAG

Nghiên cứu **text-to-video moment retrieval** trên dữ liệu AIC 2026: tìm khoảnh khắc
trong 873 video (335.477 keyframe) từ câu mô tả tiếng Anh. Nền tảng visual dùng hai image
embedding **SigLIP 2** và **BEiT-3**.

> [!IMPORTANT]
> Dự án đang bắt đầu lại phần nghiên cứu. Repository hiện chỉ có nền tảng dữ liệu, một
> index cục bộ và web UI tìm kiếm cơ bản; mọi cấu hình là thử nghiệm, chưa được chốt.

## Nhánh tích hợp OD/OCR

Nhánh `feat/kairos-od-ocr` bổ sung tùy chọn OCR và object detection đã ingest vào
Kairos UI. Dùng artifact local, không cần chạy lại model. Web cho bật/tắt từng
nguồn, nhập chữ OCR, nhãn/số lượng đối tượng và ngưỡng confidence.
[Xem luồng xử lý, cách chạy và nội dung báo cáo](docs/od-ocr-integration.md).
Menu cài đặt có tab [Planner](docs/query-planner-ui.md): Gemini API hoặc
copy/paste Gemini web, kiểm tra plan và áp dụng cấu hình theo cảnh.

## Dữ liệu

```mermaid
flowchart LR
    V[Video BTC] --> KF[Keyframe<br/>TransNetV2 + dedup]
    KF --> S[SigLIP 2 So400m<br/>1152 chiều]
    KF --> B[BEiT-3 Large COCO<br/>1024 chiều]
    S --> I[Index cục bộ<br/>FAISS + SQLite]
    B --> I
```

| Thành phần | Dataset Hugging Face | Notebook |
|---|---|---|
| Keyframe | `aqpahm/aic2026-keyframes-transnetv2` (public) | `extract-kf-transnetv2.ipynb` |
| SigLIP 2 | `aqpahm/aic2026-visual-siglip2-so400m` | `ingest-visual-siglip2-so400m.ipynb` |
| BEiT-3 | `aqpahm/aic2026-visual-beit3-large-coco-retrieval` | `ingest-visual-beit3-large-coco-retrieval.ipynb` |

Vector SigLIP 2 và BEiT-3 thuộc hai không gian khác nhau, không được ghép hoặc so
cosine trực tiếp. Chi tiết schema: [docs/data-contracts.md](docs/data-contracts.md).

## Bắt đầu nhanh

Yêu cầu Python 3.12 và [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --extra dev --extra retrieval
$env:HF_TOKEN = "<token đọc các dataset aqpahm/aic2026-*>"
uv run python scripts/build_retrieval_index.py --output-dir indexes/dev
uv run python scripts/download_keyframes.py --workers 8     # ảnh để xem, ~51 GB
```

Câu truy vấn được encode trên Colab bằng `notebooks/retrieval/query-encoder-server.ipynb`
(máy local không cần tải model), rồi:

```powershell
$env:ENCODER_KEY = "<key do notebook in ra>"
uv run python scripts/serve_ui.py --encoder-url <URL do notebook in ra>   # http://127.0.0.1:8800
```

Chi tiết: [docs/retrieval-experiments.md](docs/retrieval-experiments.md).

## Cấu trúc repository

```text
multimedia-video-rag/
├── notebooks/
│   ├── ingestion/            # Keyframe, SigLIP 2, BEiT-3 (Colab/Kaggle)
│   └── retrieval/            # Server encode câu truy vấn cho web UI
├── src/multimedia_video_rag/
│   ├── ingestion/            # Schema artifact và kiểm tra
│   └── retrieval/            # Index, tìm kiếm hai encoder, web UI
├── scripts/                  # Build index, tải ảnh, chạy UI, kiểm tra notebook
├── tests/
├── docs/                     # Trạng thái, hướng dẫn, data contract, quy ước notebook
├── AGENTS.md                 # Quy ước làm việc
└── pyproject.toml
```

`data/`, `indexes/`, `artifacts/`, `models/` đã được ignore: không commit dữ liệu,
vector, index, ảnh, token hoặc câu hỏi của BTC.

## Kiểm tra

CI chạy các bước này cho mỗi push lên `main` và mỗi pull request:

```powershell
uv run python scripts/check_notebooks.py
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Notebook trong repository phải sạch output và không chứa secret; làm sạch bản chạy từ
cloud bằng `uv run python scripts/strip_notebook_outputs.py path/to/notebook.ipynb`.
