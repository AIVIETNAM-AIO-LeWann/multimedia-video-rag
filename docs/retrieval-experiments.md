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

Mở `http://127.0.0.1:8800`. Vector mọi câu đã encode được lưu vào `--query-cache`
(`artifacts/cache/query-vectors.npz`); `--offline` tìm từ file đó mà không cần `--encoder-url`.
Giao diện chỉ còn chế độ demo (chế độ Nghiên cứu đã bỏ khỏi giao diện, xem ghi chú bên dưới); cách
chạy và kiểm tra demo: [demo.md](demo.md). Notebook encoder còn có `POST /encode_image` (tìm bằng ảnh tải lên);
`scripts/check_image_encoder.py` kiểm tra vector ảnh của server khớp với index.

- Mỗi encoder lấy top 1.000 keyframe; mọi ứng viên trong hợp hai tập được chấm bằng
  **cả hai** encoder, rồi fusion theo `rrf` (w/(60 + hạng)), `max-norm` (điểm chia cho
  điểm cao nhất của mỗi model) hoặc một encoder. Trọng số SigLIP 2 chỉnh trên UI; mặc
  định giữ một keyframe mỗi shot.
- Toàn kho được chấm bằng tích ma trận–vector trên bản FP16 của vector trong index
  (torch, khoảng 0,1 giây mỗi encoder trên CPU; không có torch thì numpy, khoảng 3 giây;
  FAISS bản pip không có AVX2 mất khoảng 1,5 giây). Lần đầu giải nén vector từ FAISS và
  cache vào `artifacts/cache/<index>/` (~1,5 GB).
- Ảnh đọc thẳng từ `keyframes.tar` theo offset. Bấm một kết quả để xem keyframe lân cận.
- **Gán nhãn và so sánh mù đã bỏ khỏi giao diện** (2026-11-21), vì đồ án không đánh giá. Server vẫn giữ
  `/api/label`, `/api/compare`, `/api/vote`, `/api/info` trả `queries` và các script `labels_to_queries.py`,
  `analyze_votes.py`; muốn dùng lại thì cần dựng lại phần giao diện đó. Nhãn ghi vào
  `artifacts/labels/labels.csv` (kèm `method`), phiếu vào `artifacts/labels/ab-votes.csv`.
- Server chỉ nghe `127.0.0.1` và chỉ dùng thư viện chuẩn Python; client từ chối encoder
  có model/revision khác với index.
- **So sánh mù** (API còn, giao diện đã bỏ): `/api/compare` chạy hai phương pháp, đổi chỗ trái/phải
  ngẫu nhiên và giấu tên; `/api/vote` ghi phiếu vào `artifacts/labels/ab-votes.csv` (câu, hai phương
  pháp, bên thắng, cấu hình). Tổng hợp:

  ```powershell
  uv run python scripts/analyze_votes.py --sheet artifacts/eval/aic2026-labeling-sheet.csv
  ```

  Mỗi cặp (câu, hai phương pháp) lấy phiếu mới nhất; báo số thắng/thua/hoà, kiểm định dấu
  chính xác, p hiệu chỉnh Holm, và kết quả theo thẻ.

### Tách câu bằng Gemini (`v2-llm`)

`v2-llm` dùng cấu trúc câu do Gemini viết (`retrieval/llm_structure.py`, prompt `structure-v1`):
một câu gộp ≤ 45 từ và các cảnh theo thứ tự, không thêm chi tiết, giữ nguyên chỗ mơ hồ. Gemini
chỉ được gọi một lần cho mỗi câu, kết quả lưu vào cache; đánh giá chỉ đọc cache, không bao giờ gọi
API. Câu chưa có trong cache thì dùng luật tách câu.

```powershell
$env:GEMINI_API_KEY = "<key>"
uv run python scripts/structure_queries.py --model gemini-3.5-flash
```

Cache `artifacts/eval/query-structure-gemini.json` ghi model, phiên bản model API trả về, prompt,
nhiệt độ và thời điểm tạo; chứa câu hỏi của BTC nên không commit. Gửi câu cho API là chia sẻ dữ
liệu với Google (gói miễn phí có thể dùng dữ liệu): kiểm tra điều khoản dữ liệu trước. UI và
`evaluate_retrieval.py` đọc cache qua `--structure-cache`; nếu UI được chạy khi có
`GEMINI_API_KEY`, câu mới gõ vào với `v2-llm` cũng được gửi tới Gemini và thêm vào cache.

## 4. Đánh giá

### Bộ câu truy vấn và gán nhãn

> **Bộ câu (phạm vi KIS + QA):** 86 câu sơ tuyển (65 KIS, 21 QA), bản dịch v3, không lọc theo nội dung.
> 5 câu TRAKE nằm ngoài phạm vi và không có trong bảng gán nhãn.

Bộ câu đánh giá lấy từ đề sơ tuyển AIC 2026 (`docs/evaluation/query-selection.md`). File
`artifacts/eval/aic2026-labeling-sheet.csv` (không commit) liệt kê 86 câu KIS và QA cần gán nhãn:

```powershell
uv run python scripts/serve_ui.py --encoder-url <ENCODER_URL> `
    --queries artifacts/eval/aic2026-labeling-sheet.csv
```

- Chọn câu ở mục "Câu đánh giá". Với TRAKE, chọn từng sự kiện E1, E2, ...: ô truy vấn đổi
  sang mô tả của sự kiện đó.
- "Đánh dấu là đáp án" ghi frame đang xem kèm `query_id` và sự kiện. Đánh dấu cả frame đầu
  và frame cuối của đoạn đúng: đoạn đáp án trải từ frame sớm nhất đến frame muộn nhất được
  đánh dấu.
- "Không tìm thấy đáp án" ghi lại câu không tìm ra. Những câu này phải được báo cáo cùng kết
  quả, vì bỏ chúng đi thì hệ thống trông tốt hơn thực tế.
- Tìm bằng nhiều fusion và xem keyframe lân cận trước khi kết luận là không tìm thấy.

```powershell
uv run python scripts/labels_to_queries.py --output artifacts/eval/queries.csv
```

Script ghép nhãn với labeling sheet thành file đánh giá, kiểm tra định dạng, và liệt kê câu
chưa gán, câu không tìm thấy và câu có nhãn mâu thuẫn (đánh dấu ở nhiều video, TRAKE thiếu
sự kiện).

Định dạng file đánh giá (`retrieval/evaluation.py`):

```text
query_id,split,task,query_en,question_en,tags,video_id,events
k001,dev,kis,A woman in a red coat crosses a snowy street,,color;single,L21_V001,12.0-15.5
t001,dev,trake,Runner crouches at the start; runner crosses the line,,sequence,L23_V010,5-6;20-25
```

`events` là các đoạn đáp án theo giây, `start-end`, nối bằng `;` theo thứ tự sự kiện: KIS/QA
có một đoạn, TRAKE có từ hai đoạn trở lên.

### Baseline: dựng lại hai paper xuất phát

`retrieval/baselines.py`, đều chấm trên điểm chính xác của toàn kho:

| Tên | Phương pháp |
|---|---|
| `siglip`, `beit3` | Một encoder |
| `rrf`, `max-norm` | Fusion của UI (top 1.000 mỗi encoder, mọi ứng viên được chấm bằng cả hai) |
| `paper-ensemble` | arXiv:2504.08384, Algorithm 3: top-50 mỗi encoder, chia điểm cao nhất, cộng có trọng số |
| `paper-ensemble+neighbor@r` | Thêm Algorithm 2 (rerank trước, ensemble sau như Hình 1 của paper): cộng điểm các keyframe trong ±r vị trí cùng video, r = 1, 2, 3 |
| `superglobal-paper` | arXiv:2504.09298 + SuperGlobal (arXiv:2308.06954) **đúng như paper viết**: câu truy vấn cũng là ứng viên láng giềng khi làm mịn; S2 = g_qe · g_d |
| `superglobal-code` | SuperGlobal **đúng như mã chính thức** (`MDescAug` + `RerankwMDA`): láng giềng chỉ trong ma trận M×M, sắp lại theo S1, S2 = g_qe · g_dr; đã đối chiếu từng hạng với bản chép lại mã gốc |

SuperGlobal cả hai bản: M = 400, K = 9, β = 0,15 (mặc định của paper/mã gốc), áp lên BEiT-3 như
GRAB. Paper 2504.08384 không ghi cửa sổ láng giềng nên có ba bản r. `paper-ensemble` chỉ trả về hợp
hai tập top-50 như trong paper, nên sau khi gộp mỗi shot về một keyframe có thể còn ít hơn 100 kết
quả (cột `returned`).

**Tìm theo thời gian** (`retrieval/temporal.py`, `scripts/evaluate_temporal.py`): từ một frame mốc,
`dual-query` (Alg. 4 của 2504.08384: đi trái với câu mốc đầu, đi phải với câu mốc cuối, tối đa 20
keyframe, chọn cặp tổng điểm cao nhất) và `abts` (2504.09298: c = λs·s + λt·độ ổn định trong cửa sổ
10/15/20 s; λs = λt = 1, ±2 láng giềng, vì paper không ghi) dự đoán khoảnh khắc [đầu, cuối]; `pivot-shot`
(cả shot chứa frame mốc) làm mốc so sánh. Frame mốc lấy theo hai cách: `oracle` (keyframe giữa đoạn
đáp án) và `system` (top-1 của một baseline). Thước đo: IoU với đoạn đáp án nới ±2 s, có chồng lấn
không, sai số đầu/cuối (giây). Câu mốc đầu/cuối hiện là sự kiện đầu và cuối của bộ tách bằng luật;
sẽ thay bằng bản tách của Gemini.

```powershell
uv run python scripts/evaluate_temporal.py --queries artifacts/eval/queries.csv --split dev
```

### Phân tích

- `scripts/analyze_results.py --ranks artifacts/retrieval-eval/per-query-ranks.csv --reference beit3`
  ghi `analysis.md`: bảng tổng hợp, mỗi phương pháp so với phương pháp tham chiếu (chênh lệch MRR và
  điểm AIC kèm khoảng tin cậy 95% bootstrap theo video, kiểm định hoán vị dấu, d_z, McNemar cho
  R@1/5/20, p hiệu chỉnh Holm), và kết quả theo thẻ (cấu trúc câu, chủ đề, thuộc tính, kết luận sàng
  lọc cũ `screen:*`). `retrieval/statistics.py` chứa các phép kiểm định.
- `scripts/analyze_encoders.py --queries artifacts/eval/queries.csv` đo mức bổ sung giữa hai encoder:
  z của frame đúng ở mỗi encoder (δ), tương quan ρ trên toàn kho, R@k của từng encoder, của oracle
  (chọn encoder tốt hơn cho từng câu) và của tổng z, cùng điều kiện để cộng đều trọng số thắng encoder
  mạnh hơn (`docs/research/foundations.md` mục 4.3).

### Chạy

```powershell
$env:ENCODER_KEY = "<key>"
uv run python scripts/evaluate_retrieval.py --queries artifacts/eval/queries.csv `
    --encoder-url <ENCODER_URL> --split dev
```

Vector câu truy vấn được lưu vào `artifacts/eval/query-vectors.npz` kèm revision của model.
Lần sau, nếu file đã có đủ câu, không cần `--encoder-url`. Mặc định script chạy mọi baseline. Script
báo R@1/5/20/100, V@1/5/20/100 (đúng video, ở bất kỳ đâu trong video), MRR và điểm kiểu AIC (1 / 0,8 / 0,6 / 0,4 / 0,2 cho đáp án đúng đầu tiên ở hạng 1 / ≤5 / ≤20 / ≤50 /
≤100), riêng từng task và gộp chung. Một frame được tính là đúng khi thuộc đúng video và nằm
trong đoạn đáp án, nới thêm ±2 s. Mọi phương pháp được chấm trên danh sách keyframe (với
TRAKE, trúng một sự kiện là đủ); `evaluation.sequence_credit` và cột `S@k` dành cho phương pháp
trả về một keyframe cho mỗi sự kiện. Kết quả, hash của file câu truy vấn và file vector, cùng
revision của index và encoder được ghi vào `artifacts/retrieval-eval/`.

**Thống kê hub** (tuỳ chọn, cho hiệu chỉnh hub ở kiến trúc v2; tính một lần cho mỗi index, cần
server encoder):

```powershell
uv run python scripts/build_hub_stats.py --encoder-url <ENCODER_URL>
```

Script encode bộ ~185 mô tả cảnh chung (`retrieval/data/hub-query-bank.txt`), chấm toàn kho và
lưu độ lệch hub của từng keyframe vào `artifacts/cache/<index>/hub-stats.npz`, gắn với hash của
bộ câu, thời điểm tạo index và revision encoder; file không khớp bị từ chối.
