<div align="center">

# 🎬 Multimedia Video RAG

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/readme-hero.svg">
  <img src="docs/assets/readme-hero.gif" width="1040" alt="Robot cuộn phim vẫy tay cùng kính lúp, tên lửa và kho dữ liệu hoạt hình — Video, Vision, Language.">
</picture>

**Tìm kiếm khoảnh khắc video từ mô tả ngôn ngữ tự nhiên**

Ingest trên Colab/Kaggle · Artifact có thể kiểm chứng · Truy hồi và đánh giá cục bộ

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-FFD43B?style=for-the-badge&amp;logo=python&amp;logoColor=white&amp;labelColor=306998">
  <img alt="FAISS vector search" src="https://img.shields.io/badge/Vector_search-FAISS-FF63C5?style=for-the-badge&amp;labelColor=9B2389">
  <img alt="SQLite metadata" src="https://img.shields.io/badge/Metadata-SQLite-26D9E8?style=for-the-badge&amp;logo=sqlite&amp;logoColor=white&amp;labelColor=066B86">
</p>
<p>
  <img alt="GPU Colab" src="https://img.shields.io/badge/GPU-Colab-FFCA28?style=for-the-badge&amp;logo=googlecolab&amp;logoColor=white&amp;labelColor=E66700">
  <img alt="GPU Kaggle" src="https://img.shields.io/badge/GPU-Kaggle-3CCBFF?style=for-the-badge&amp;logo=kaggle&amp;logoColor=white&amp;labelColor=0968C7">
  <img alt="Hugging Face artifacts" src="https://img.shields.io/badge/Artifacts-Hugging_Face-BE92FF?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD43B&amp;labelColor=6F3ABA">
</p>

[🚀 Bắt đầu](#quickstart) · [🎞️ Luồng ingest](#offline) · [🔎 Tìm kiếm](#retrieval) · [📦 Artifact](#artifacts) · [📚 Tài liệu](#documentation)

</div>

Kho mã nghiên cứu **truy hồi video đa phương thức**: trích keyframe, xây dựng đặc trưng, kiểm tra artifact và thử nghiệm tìm kiếm theo khoảnh khắc. Các job GPU chạy trên cloud; index, giao diện xem keyframe và công cụ đánh giá chạy local.

### Chọn đúng nhánh

| Nhánh | Nội dung |
|---|---|
| **[`main`](https://github.com/AIVIETNAM-AIO-LeWann/multimedia-video-rag/tree/main)** | Pipeline ingest, data contract, audit và retrieval thử nghiệm; web baseline dùng SigLIP 2 + BEiT-3. |
| **[`feat/kairos-od-ocr`](https://github.com/AIVIETNAM-AIO-LeWann/multimedia-video-rag/tree/feat/kairos-od-ocr)** | Kairos UI với tùy chọn OCR/OD đã ingest và LLM planner: Gemini API hoặc copy/paste JSON từ Gemini web. |

Muốn thử bản tích hợp mới, xem [luồng OCR/OD](https://github.com/AIVIETNAM-AIO-LeWann/multimedia-video-rag/blob/feat/kairos-od-ocr/docs/od-ocr-integration.md) và [cách dùng planner](https://github.com/AIVIETNAM-AIO-LeWann/multimedia-video-rag/blob/feat/kairos-od-ocr/docs/query-planner-ui.md) trên nhánh tương ứng. Phần hướng dẫn bên dưới mô tả **code trên `main`**.

> [!NOTE]
> Retrieval, fusion và reranking hiện phục vụ thử nghiệm. Chưa có benchmark ground
> truth đầy đủ để chọn kiến trúc cuối cùng. Trạng thái từng module nằm trong
> [sổ theo dõi dự án](docs/project-status.md); sơ đồ không phải kết quả đánh giá model.

<a id="quickstart"></a>
## Bắt đầu

Cần **Python 3.12** và [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AIVIETNAM-AIO-LeWann/multimedia-video-rag.git
cd multimedia-video-rag
uv sync --locked --extra dev
```

| Bạn muốn làm gì? | Đi tiếp ở đâu? |
|---|---|
| Chạy job GPU, pilot hoặc tiếp tục phiên bị ngắt | [Hướng dẫn notebook](notebooks/README.md) |
| Kiểm tra artifact đã ingest | [Audit và marker](#audit) |
| Dựng index và mở web local | [Tìm kiếm thử nghiệm](#retrieval) |
| Tạo query vector trên cloud | [Encoder server](notebooks/retrieval/query-encoder-server.ipynb) hoặc [encode theo lô](notebooks/retrieval/encode-query-vectors.ipynb) |
| Gán nhãn và so sánh phương pháp | [Giao thức đánh giá](docs/retrieval-experiments.md#4-gán-nhãn-và-đánh-giá) · [CSV mẫu](docs/evaluation/queries-template.csv) |
| Thử giao diện Kairos với OCR/OD và planner | [Nhánh tích hợp](https://github.com/AIVIETNAM-AIO-LeWann/multimedia-video-rag/tree/feat/kairos-od-ocr) |

Các dataset private cần `HF_TOKEN` có quyền đọc phù hợp. Notebook ghi output lên Hub còn cần quyền ghi; đặt token trong Secrets hoặc biến môi trường.

<a id="offline"></a>
## Từ video đến artifact

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/offline-ingestion-dark.svg">   <img src="docs/diagrams/offline-ingestion-light.svg" alt="Phụ thuộc các job ingest: video đi qua TransNetV2 để tạo keyframe cho visual, OD, caption và OCR pilot; ASR đọc trực tiếp video gốc.">
</picture>

**ASR đọc video gốc.** Các job visual, OD, caption và OCR đọc chung tập keyframe, nhưng ghi artifact vào dataset riêng. OCR trên `main` được ghi nhận ở mức preflight/pilot; PP-OCRv6 được giữ để đối chiếu hạn chế ký tự tiếng Việt.

| Nguồn thông tin | Phương pháp trong notebook | Đầu ra chính |
|---|---|---|
| Shot và keyframe | TransNetV2 + pHash/OpenCLIP dedup | Ảnh, frame index, shot, timestamp |
| Visual | SigLIP 2 So400m · BEiT-3 Large COCO Retrieval | Hai tập vector riêng: **1152 / 1024 chiều** |
| Lời nói | ChunkFormer RNNT Large Vietnamese, Whisper fallback | Transcript và khoảng thời gian |
| Đối tượng | WeDetect Large, vocabulary 400 nhãn | Nhãn, confidence, bounding box |
| Caption | BLIP-2 OPT 2.7B COCO | Mô tả tiếng Anh của keyframe |
| Chữ trong ảnh | HunyuanOCR; PP-OCRv6 đối chiếu | Text, vùng chữ, trạng thái OCR |

Không ghép vector của hai model visual hoặc so cosine chéo không gian. [Danh mục notebook và dataset output](notebooks/README.md#danh-mục-notebook) ghi cấu hình chi tiết của từng job.

### Chạy trên Colab hoặc Kaggle

1. Mở notebook trong [`notebooks/ingestion`](notebooks/ingestion/), bật GPU và Internet.
2. Tạo secret `HF_TOKEN`; kiểm tra input/output repository, revision và cấu hình pilot.
3. Chạy một ít video, kiểm tra Parquet và marker trước khi mở toàn bộ dữ liệu.
4. Nếu phiên bị ngắt, chạy lại notebook. Chỉ video có **marker hợp lệ** mới được skip.
5. Chạy audit cuối trước khi kết luận ingest hoàn tất.

Notebook hỗ trợ worker theo số GPU và giảm batch khi CUDA OOM. Hướng dẫn [pilot, resume và xử lý runtime](notebooks/README.md#pilot-chạy-toàn-bộ-và-resume) được giữ riêng để README gọn và dễ tìm.

<a id="retrieval"></a>
## Tìm kiếm thử nghiệm

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/visual-search-dark.svg">   <img src="docs/diagrams/visual-search-light.svg" alt="Web visual trên main: query tiếng Anh lấy vector từ encoder cloud hoặc file đã encode, tìm trên index local, fusion và gộp shot rồi hiển thị keyframe.">
</picture>

Web baseline trên `main` tìm bằng **SigLIP 2 + BEiT-3**. Có encoder URL thì query được encode trên Colab/Kaggle. Không có server thì chỉ dùng được query có ID và nội dung khớp vector đã lưu; model/revision và số chiều phải khớp index. CLI có các cấu hình thử nghiệm ASR/caption/OD riêng, mô tả trong [hướng dẫn retrieval](docs/retrieval-experiments.md).

### 1. Chuẩn bị index và ảnh

Sau khi đặt `HF_TOKEN` trong môi trường:

```bash
uv run python scripts/build_retrieval_index.py --output-dir indexes/dev
uv run python scripts/download_keyframes.py --workers 8
```

Builder trên `main` tải artifact keyframe/visual/ASR/OD/caption và dựng FAISS + SQLite; ảnh keyframe được tải riêng để hiển thị. Bước này cần dung lượng đĩa và quyền truy cập dataset, không chỉ tải mã nguồn. Có thể dùng `--video-id L21_V001` để thử build phạm vi nhỏ trước; xem [các tùy chọn](scripts/build_retrieval_index.py).

### 2. Mở encoder và web

Chạy [`query-encoder-server.ipynb`](notebooks/retrieval/query-encoder-server.ipynb) trên cloud, đưa `indexes/dev/manifest.json` vào notebook, lấy URL và key của phiên đó.

```bash
export ENCODER_KEY='<key từ notebook encoder>'
uv run python scripts/serve_ui.py --encoder-url '<URL từ notebook encoder>'
```

Mở **http://127.0.0.1:8800**. Tìm bằng câu tiếng Anh, chọn cách fusion, xem keyframe lân cận và đánh dấu đáp án. UI đọc ảnh từ TAR, không cần giải nén toàn bộ.

<details>
<summary><strong>Không giữ encoder server chạy liên tục</strong></summary>

Dùng [`encode-query-vectors.ipynb`](notebooks/retrieval/encode-query-vectors.ipynb) để encode trước một CSV query và tải file vector về. Web nhận đường dẫn qua `--queries` và `--query-vectors`; query mới hoặc nội dung sửa sau khi encode cần được encode lại.

```bash
uv run python scripts/serve_ui.py \
  --queries artifacts/queries.csv \
  --query-vectors artifacts/query_vectors.npz
```

Máy local vẫn cần index và ảnh keyframe. Chế độ này không tự tạo vector cho câu query bất kỳ.

</details>

<a id="artifacts"></a>
## Artifact và tính nhất quán

Khóa nối dữ liệu trên ảnh:

```text
frame_uid = "{video_id}:{frame_idx}"
```

`frame_idx` là chỉ số frame gốc, bắt đầu từ 0. ASR giữ timeline của video; không biến segment lời nói thành frame. Không join chỉ bằng tên ảnh hoặc `sample_n`.

| Module | Artifact mỗi video | Marker hoàn tất |
|---|---|---|
| Keyframe | `keyframes.tar`, `frames.parquet` | `_SUCCESS.json` |
| Visual | `embeddings.safetensors`, `frames.parquet` | `_VISUAL_SUCCESS.json` |
| ASR | `asr.parquet`, `asr_chunks.parquet` | `_ASR_SUCCESS.json` |
| OD | `detections.parquet`, `frames.parquet` | `_OD_SUCCESS.json` |
| Caption | `captions.parquet` | `_CAPTION_SUCCESS.json` |
| OCR | `ocr.parquet`, `ocr_regions.parquet` | `_OCR_SUCCESS.json` |

Marker được ghi **sau khi upload đủ artifact**. Build index kiểm tra marker và `frame_uid`, ghi ra thư mục `.partial`, rồi mới publish khi hoàn tất. [Data contract](docs/data-contracts.md) mô tả schema, provenance và version.

<a id="audit"></a>
### Audit dữ liệu đã ingest

```bash
uv run python scripts/audit_hf_ingestion.py --quick
uv run python scripts/audit_hf_ingestion.py --video-id L21_V001 --video-id L30_V096
```

Bỏ `--quick` và `--video-id` để audit đầy đủ. Audit dùng danh sách video thực tế, không coi ID bị khuyết trong dãy số là dữ liệu thiếu. Kết quả nằm trong `artifacts/ingestion-audit/`; `--verify-large-hashes` tải cả file vector lớn, chỉ bật khi cần đối chiếu hash sâu.

<a id="documentation"></a>
## Bản đồ mã nguồn và tài liệu

```text
notebooks/ingestion/          Job GPU tạo artifact
notebooks/retrieval/          Encode query theo lô hoặc qua server
src/multimedia_video_rag/
  ingestion/                 Schema, validator, audit
  retrieval/                 Build index, search, fusion, đánh giá, web UI
scripts/                     Các lệnh vận hành
tests/                       Kiểm thử bằng fixture
docs/diagrams/               Sơ đồ Archify, bản sáng/tối và nguồn JSON
```

| Tài liệu | Nội dung |
|---|---|
| [Trạng thái dự án](docs/project-status.md) | Tiến độ và giới hạn từng module |
| [Vận hành notebook](notebooks/README.md) | GPU, pilot, resume, cấu hình từng job |
| [Data contract](docs/data-contracts.md) | Identity, schema, revision và marker |
| [Retrieval](docs/retrieval-experiments.md) | CLI/UI, baseline, fusion và đánh giá |
| [Chuẩn ingestion](docs/ingestion-standard.md) | Quy ước viết và sửa notebook |
| [Nguồn sơ đồ](docs/diagrams/README.md) | Phạm vi, revision và cách tái tạo hình |

### Kiểm tra và đóng góp

```bash
uv run python scripts/check_notebooks.py
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Đọc [AGENTS.md](AGENTS.md) trước khi sửa pipeline. Notebook nguồn phải sạch output/execution count; ghi model/source revision, schema và cấu hình quan trọng vào marker. Giữ query version và cấu hình đánh giá để có thể tái lập kết quả.

Repository lưu **code, schema và tài liệu**. Video, model weight, keyframe, embedding, index, cache và token nằm ngoài Git; `data/`, `artifacts/`, `indexes/`, `models/` đã được ignore. Không đưa notebook đã chạy có output hoặc credential vào commit.
