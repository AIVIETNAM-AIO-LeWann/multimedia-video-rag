# Tích hợp OD và OCR đã ingest vào Kairos UI

Nhánh `feat/kairos-od-ocr`, dựa trên `feat/kairos-demo-ui` tại `cb960fc`.
Mục tiêu là luồng cơ bản dùng lại artifact, phục vụ demo ứng dụng và báo cáo.
Không thay encoder, chạy lại OCR/OD hoặc tải model/video/dataset trong luồng này.

## Luồng xử lý

```mermaid
flowchart TD
    A[Query + lựa chọn trên web] --> V[Visual hiện có: SigLIP 2 + BEiT-3]
    A --> O{Bật OCR?}
    A --> D{Bật OD?}
    O -->|Có| T[Tìm token trong text OCR đã ingest: SQLite FTS5]
    D -->|Có| P[Khớp nhãn + số lượng + ngưỡng confidence trong OD đã ingest]
    V --> F[Hợp nhất thứ hạng RRF k=60]
    T --> F
    P --> F
    F --> C[Tùy chọn bắt buộc điều kiện cùng frame + gộp shot]
    C --> R[Kết quả: keyframe hoặc moment visual + bằng chứng tại frame đại diện]
```

Có hai bước riêng:

1. Offline: đọc artifact local, kiểm tra marker/source revision/frame identity rồi
   tạo `indexes/evidence/{evidence.sqlite,manifest.json}` gắn đúng index visual.
   Đây là dựng index bổ sung từ dữ liệu đã ingest, không phải inference model.
2. Online: nhận query và lựa chọn OCR/OD, tìm kiếm, kết hợp thứ hạng và hiển thị.
   OCR không cần embedding ở phiên bản cơ bản này. Object labels có thể do người dùng chọn hoặc do planner cũ đề xuất rồi review.
   [Cách dùng Planner trong menu cài đặt](query-planner-ui.md).

Visual index giữ schema 3. OD/OCR nằm ở thư mục riêng để dùng lại visual index
và FAISS hiện có. Sidecar được ràng buộc với manifest và thứ tự frame của index
visual; thay index visual phải dựng lại sidecar.

## Xem giao diện trước khi nạp index

```bash
uv run python scripts/serve_ui.py --preview --port 8800
```

Mở `http://127.0.0.1:8800`. Bấm biểu tượng ba thanh chỉnh ở góc trên bên phải để mở cài đặt OCR/OD.
Chế độ này không nạp index hoặc trả kết quả tìm kiếm; API search báo dữ liệu chưa
được nạp. Khi có index, chạy lại lệnh bình thường với `--evidence-index`.

## Artifact local đầu vào

```text
data/hf/od/data/L21/L21_V001/
    frames.parquet
    detections.parquet
    _OD_SUCCESS.json

data/hf/ocr/data/L21/L21_V001/
    ocr.parquet
    ocr_regions.parquet
    _OCR_SUCCESS.json
```

Cấu trúc lặp lại cho các video có trong index visual, không suy đoán ID video theo
số thứ tự. `--od-root`/`--ocr-root` chỉ tới thư mục ngay trên `data/`.

- OD: schema 2 của WeDetect, status frame `detected` hoặc `empty_valid`;
  detections có `label_en`, `label_vi`, `confidence`, `x1_norm/y1_norm/x2_norm/y2_norm`.
  Số detection phải khớp frame inventory, nhãn thuộc vocabulary trong marker.
- OCR: contract Hunyuan schema 1 hoặc PP-OCR schema 6; mỗi frame có text,
  `ocr_status`, `has_text`, `region_count`; file regions giữ text và bbox chuẩn hóa.
  Hash hai Parquet phải khớp marker. Không đoán một schema khác nếu tên cột đổi.
- `frame_uid` phải khớp chính xác keyframe của từng video; video/timestamp/image
  identity được đối chiếu khi có. Marker phải ghi source repo/revision đúng nguồn
  keyframe của visual index, model ID và trạng thái hoàn tất.
- `no_text` / `empty_valid` khác với thiếu artifact. OCR lỗi/truncated được giữ
  để xem nhưng không đưa vào chỉ mục text tìm kiếm.
- Mặc định yêu cầu tất cả video có dữ liệu. `--allow-partial` chỉ cho phép thiếu
  toàn bộ một video và ghi coverage; file thiếu dở, sai hash hoặc sai ID vẫn lỗi.
- Output phải là thư mục mới. Chỉ publish sau khi toàn bộ phần được nạp hợp lệ;
  marker gốc của OD v2 chưa có hash Parquet thì lưu hash tính lại vào manifest.

## Chạy với dữ liệu có sẵn

Trong checkout nhánh riêng, cài dependencies có sẵn của repo như trước:

```bash
uv sync --extra dev
```

Sau khi tải artifact về đúng các thư mục local, dựng sidecar một lần:

```bash
uv run python scripts/build_evidence_index.py \
  --index indexes/dev \
  --od-root data/hf/od \
  --ocr-root data/hf/ocr \
  --output indexes/evidence
```

Đường dẫn có thể trỏ sang thư mục đang chứa visual/index/artifact của checkout
khác. Không cần copy hoặc dựng lại visual index. Có thể chỉ truyền một trong
hai root; UI chỉ cho bật module thực sự được nạp.

Chạy web với encoder/query cache visual như bình thường:

```bash
uv run python scripts/serve_ui.py \
  --index indexes/dev \
  --keyframes data/hf/keyframe \
  --evidence-index indexes/evidence \
  --encoder-url https://DIA_CHI_ENCODER
```

`ENCODER_KEY` vẫn dùng cơ chế cũ của UI. Với query visual đã cache, dùng
`--offline --query-cache artifacts/cache/query-vectors.npz` thay cho encoder URL.
Khi chọn `Selected evidence only`, không encode query visual; chỉ cần sidecar và
index local. Không truyền `--evidence-index` thì web vẫn tìm visual như trước.
Địa chỉ mặc định: `http://127.0.0.1:8800`.

Ở workspace hiện tại có thể dùng môi trường Python đã có, không cài mới:

```bash
cd /home/lequang/AIO_2026/multimedia-video-rag-kairos-od-ocr
PYTHONPATH=src ../multimedia-video-rag/.venv/bin/python scripts/build_evidence_index.py \
  --index /DUONG_DAN_INDEX_VISUAL \
  --od-root /DUONG_DAN_ARTIFACT_OD \
  --ocr-root /DUONG_DAN_ARTIFACT_OCR \
  --output indexes/evidence
```

Cùng tiền tố `PYTHONPATH=src ../multimedia-video-rag/.venv/bin/python` khi chạy
`scripts/serve_ui.py`. Cần `PYTHONPATH=src` để dùng code nhánh này, vì môi trường
Python cũ có thể được cài editable từ checkout khác.

## Planner và các lựa chọn trên web

Bấm biểu tượng **ba thanh chỉnh ở góc trên bên phải**. Tab **Search** chỉnh OCR/OD;
tab **Planner** phân tích query qua API hoặc copy/paste Gemini web theo
[hướng dẫn planner](query-planner-ui.md). Các tùy chọn Search:

| Lựa chọn | Tác dụng |
|---|---|
| Use OCR | Thêm nhánh tìm chữ đã ingest |
| Text in image | Chữ mong đợi, ví dụ `Hà Nội`; để trống thì dùng query chính |
| Ignore Vietnamese accents | Tìm thêm theo dạng bỏ dấu, không sửa dữ liệu gốc |
| Use OD | Thêm nhánh nhãn đối tượng |
| Objects | `person:2,bicycle:1` hoặc `người:2,xe đạp:1`; số lượng tối thiểu |
| Minimum OD score | Chỉ tính detection có confidence >= ngưỡng, mặc định 0.3 |
| Visual + selected evidence | Hợp nhất ứng viên visual với kết quả OCR/OD |
| Selected evidence only | Chỉ lấy frame đáp ứng tất cả điều kiện OCR/OD đã chọn |
| Require all selected evidence | Trong hybrid, chỉ giữ frame đáp ứng mọi điều kiện |

Tắt cả hai checkbox thì kết quả xếp hạng visual không đổi. Nếu module chưa nạp,
checkbox bị vô hiệu hóa; API từ chối yêu cầu bật module không có, không bỏ qua
âm thầm. Coverage và số video thiếu hiển thị trong panel.

Ví dụ: query visual `people riding bicycles on a street`, OCR `Hà Nội`, OD
`person:2,bicycle:1`. Hybrid ưu tiên kết quả có bằng chứng ở nhiều nguồn. Bật
Require nếu cần vừa có chữ vừa có hai người và một xe đạp trong **cùng frame**.
OCR/OD sai hoặc thiếu có thể làm bộ lọc này bỏ lỡ kết quả đúng; mặc định chỉ
bổ sung thứ hạng để dễ kiểm tra.

Chi tiết kết quả hiển thị text/status OCR và label/count/max confidence của OD
đã lưu. Số lượng ở phần chi tiết là toàn bộ detections đã lưu; điều kiện ngưỡng
được áp dụng riêng khi tìm kiếm. Không suy ra OCR đúng chỉ vì `ocr_status=ok`.

## Quy tắc tìm kiếm và giới hạn cần nêu trong báo cáo

- OCR dùng AND của các token chữ, không dùng cú pháp FTS người dùng nhập trực
  tiếp, không phải semantic embedding hay exact phrase search. Các từ có thể ở
  nhiều dòng khác nhau trên cùng ảnh. Mặc định phân biệt dấu tiếng Việt.
- OD khớp nhãn chính xác từ vocabulary đã ingest, số lượng tối thiểu và confidence.
  Nhiều điều kiện OD phải cùng frame, không cộng số lượng qua video/shot.
- Hybrid dùng tối đa 500 ứng viên từ phương pháp visual đã chọn và kết quả
  OCR/OD trên toàn index evidence. RRF bằng tổng `1/(60 + rank)` cho các nguồn
  mà frame xuất hiện, trọng số bằng nhau. Không cộng trực tiếp cosine, BM25 và
  confidence. Đây là cấu hình cơ bản chưa được tối ưu hoặc đánh giá chất lượng.
- Sau fusion, gộp trùng `(video_id,shot_id)` nếu bật collapse. Pool trước collapse
  tối đa `max(500,20*limit)` nên có thể trả ít hơn limit nếu nhiều frame trùng shot.
- Chỉ kiểm tra bằng chứng ở frame đang hiển thị. Moment visual giữ span/score gốc;
  bằng chứng không có nghĩa mọi frame trong span đều chứa đối tượng/chữ đó.
  Ứng viên chỉ đến từ OCR/OD là keyframe (`moment=null`).
- Anchor/refine của visual không tự áp dụng điều kiện OCR/OD; UI không cung cấp
  các nút đó trên lượt tìm có evidence. Tìm ảnh tương tự là một lượt visual mới.
- Không thêm OCR/OD vào blind A/B research để tránh đổi ý nghĩa baseline cũ.
- Chưa đánh giá recall/mAP/CER trên dữ liệu thật của nhánh này; kiểm tra chức năng
  không phải bằng chứng chất lượng tăng. Chưa chạy tích hợp trên tập artifact OD/OCR thật trong lần làm này.

## API dùng trong báo cáo/minh họa

```json
{
  "query": "people riding bicycles on a street",
  "method": "v2-full",
  "limit": 100,
  "evidence": {
    "use_ocr": true,
    "ocr_text": "Hà Nội",
    "fold_accents": false,
    "use_od": true,
    "objects": "person:2,bicycle:1",
    "confidence": 0.3,
    "mode": "hybrid",
    "required": false
  }
}
```

Gửi tới `POST /api/search`. Kết quả có `evidence_ranks`, `multimodal_score`,
`evidence.ocr` và `evidence.od` của từng frame; `query.evidence` ghi lại toàn bộ
lựa chọn đã áp dụng. Điểm fusion không phải xác suất đúng. `GET /api/info` trả
coverage và vocabulary để UI chọn nhãn.

## Kiểm tra thực hiện trên nhánh này

- 22 ca kiểm thử mới cho marker/hash/frame identity, dữ liệu thiếu, text OCR lỗi,
  nhãn và số lượng OD, bật/tắt controls, hybrid/only, hồi quy visual và HTTP.
  Các ca này đạt; fixture chỉ nằm trong `tests/`, không là một chế độ của web.
- Lượt toàn repo: **414 passed, 4 skipped, 1 failed**. Lỗi còn lại là
  `tests/test_hub.py::test_the_bundled_bank_is_usable` do nhánh gốc không chứa
  `src/multimedia_video_rag/retrieval/data/hub-query-bank.txt`. Không tạo bank
  mới hoặc đổi cấu hình nghiên cứu visual trong phạm vi tích hợp này.
- Notebook checker đạt (3 ingestion, 1 retrieval). Lint/format các file thay đổi đạt.
  Kiểm tra lint/format toàn repo vẫn báo hai script có sẵn
  `scripts/audit_thesis_latex.py`, `scripts/build_thesis_latex.py` chưa chuẩn hóa.
- Đã kiểm tra cú pháp JavaScript, trạng thái bật/tắt/disabled và payload gửi query
  bằng JavaScript; đã gọi HTTP thật trên localhost trong test. Chưa kiểm tra render
  bằng trình duyệt hoặc chất lượng tìm kiếm trên artifact thật.
