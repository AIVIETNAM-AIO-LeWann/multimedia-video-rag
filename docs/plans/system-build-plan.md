# Kế hoạch xây dựng hệ thống truy vấn video (visual-only)

> Ngày lập: 2026-11-21 (bản 2, viết lại sau khi đọc hết UI, test, notebook encoder và đo trên máy).
> Phạm vi: đồ án cơ sở ngành. Mục tiêu là **một hệ thống chạy được, ổn định, demo mượt**; không
> benchmark, không gán nhãn.
> Kế thừa: `docs/plans/architecture-v2.md` (khối [0]–[7]), `docs/research/foundations.md`.
> Quy tắc repo: `AGENTS.md` (notebook, dữ liệu, secret, bốn lệnh kiểm tra).

> **Cập nhật giao diện (2026-11-21):** S4 đã được dựng lại hoàn toàn theo skill UI/UX: chế độ Nghiên cứu
> bị bỏ, chỉ còn một giao diện demo (các mục nhắc tới "Demo | Nghiên cứu" bên dưới là thiết kế cũ). Xem
> `docs/demo.md` cho hành vi hiện tại.
>
> **Tiến độ (2026-11-21):** S1 (cache + offline), S2 (API khoảnh khắc), S3 (ảnh tương tự), S4 (giao diện
> Demo), S5 (tải ảnh ngoài lên), S6 (`smoke_demo.py`, `docs/demo.md`, đồng bộ tài liệu) đã xong, có test.
> S5 chưa chạy với model thật trên Colab (xem `scripts/check_image_encoder.py`). S0 (commit phần đang
> có) chưa làm vì chưa được đồng ý. Số đo thời gian ở mục
> 1.2 là một lần đo trên máy phát triển; lần chạy `smoke_demo.py` sau đó cho số nhỏ hơn nhiều
> (trung vị khoảng 70 ms với vector ảnh làm truy vấn), nên các số này chỉ có giá trị tham khảo và
> thay đổi theo máy và lúc đo.

## Mục lục

1. Hiện trạng (đo trên máy) và chặng tiếp theo
2. Tài liệu và kỹ thuật liên quan
3. Tiêu chí sàng lọc và bộ tri thức chọn lọc
4. Vận dụng vào hệ thống và các đánh đổi
5. Phương án tổng thể
6. Kế hoạch triển khai chi tiết (S0–S6)
7. Rà soát rủi ro và mẹo giữ hệ thống chạy mượt
8. Giả định và điều cần xác nhận
9. Checklist 3 việc làm ngay

---

## 1. Hiện trạng và chặng tiếp theo

### 1.1 Thành phần đã có (kiểm tra trực tiếp)

| Thành phần | File | Ghi chú |
|---|---|---|
| Keyframe theo shot (TransNetV2, đã khử trùng lặp) | HF `aqpahm/aic2026-keyframes-transnetv2`; ảnh local `data/hf/keyframe/data/*/*/keyframes.tar` | 873 video, 335.477 keyframe; **cả 873 file tar đã tải** |
| SigLIP 2 `google/siglip2-so400m-patch16-384`, d = 1152 | `indexes/dev/siglip.faiss` | FP16, IP |
| BEiT-3 `microsoft/beit3-large-patch16-384-coco-retrieval`, d = 1024 | `indexes/dev/beit3.faiss` | FP16, IP |
| Metadata: `frame_row, frame_uid, video_id, level, shot_id, timestamp_sec, image_path` | `indexes/dev/metadata.sqlite`, `search.RetrievalIndex` | `frame_row` = 0..N−1, liền theo video |
| Ma trận FP16 để chấm toàn kho | `system.DenseScorer`, cache `artifacts/cache/dev/*.fp16.npy` | Cache đã có |
| Server encode câu (SigLIP 2 + BEiT-3 text) | `notebooks/retrieval/query-encoder-server.ipynb` (FastAPI + cloudflared, `X-API-Key`) | `/health`, `/encode` (≤ 64 câu, ≤ 2000 ký tự), câu cắt ở 64 token |
| Client + kiểm tra revision | `remote_encoder.py` (`check_models`, LRU 512 câu trong RAM) | |
| Cache vector câu ra file `.npz` | `query_vectors.QueryVectorStore` | **UI chưa dùng** |
| Tách câu bằng luật | `query_structure.split_events` | Tách ở `, then`, câu bắt đầu bằng `Then/Next/Finally/After...`; tối đa 8 phần; **không thay đại từ** |
| Tách câu bằng Gemini (tuỳ chọn) | `llm_structure.GeminiStructurer` | Cần `GEMINI_API_KEY` |
| Baseline | `system.dual_encoder_search` (`rrf`, `max-norm`, `siglip`, `beit3`), `baselines.py` (`paper-ensemble*`, `superglobal-*`) | |
| Pipeline v2 | `pipeline.MomentSearcher`, `V2_METHODS`: `v2-z`, `v2-moment`, `v2-parts`, `v2-prf`, `v2-llm` | `V2Result` có `moments`, `spans`, `parts`, `prf_applied` |
| Một cửa vào cho mọi phương pháp | `methods.MethodRunner.run()` → `list[int]` | |
| Web server | `scripts/serve_ui.py` (`http.server`, không framework) | `/api/info`, `/api/search`, `/api/context`, `/img/<row>`, `/api/label`, `/api/compare`, `/api/vote` |
| Giao diện | `retrieval/ui.html` (một file, JS thuần, có dark mode) | Lưới kết quả, khung chi tiết + dải keyframe lân cận, gán nhãn, so sánh mù |
| Test | `tests/` | **221 test xanh** (2026-11-21); `test_ui_server.py` có fixture `stub_server` (encoder giả) và `index` (index nhỏ) |

### 1.2 Số đo trên máy này (2026-11-21)

Đo bằng script nháp: vector ảnh có sẵn của keyframe ngẫu nhiên đóng vai vector câu (đo phần tìm kiếm,
không gồm thời gian gọi Colab). CPU, torch 2.14, numpy 2.5.3.

| Hạng mục | Kết quả |
|---|---|
| Load metadata (`RetrievalIndex`) | 1,3 s |
| Load ma trận FP16 từ cache `.npy` | 23,6 s (một lần lúc khởi động) |
| RAM tiến trình sau khi load | 1,71 GiB, sau 30 lần tìm 1,74 GiB |
| Chấm toàn kho 1 encoder 1 câu | SigLIP 2: 144 ms; BEiT-3: 133 ms |
| `rrf` | ~300 ms |
| `v2-moment` (câu một cảnh / câu ba cảnh) | 304 / 384 ms |
| `v2-parts` (một cảnh / ba cảnh) | 345 / **1.056 ms** (4 câu × 2 encoder) |
| `v2-prf` (một cảnh / ba cảnh) | 681 / **2.127 ms** |
| Gom 4 câu vào một phép nhân ma trận FP16 | 2.240 ms, **chậm hơn** 4 lần nhân vector (FP16 GEMM trên CPU kém) → không tối ưu theo hướng này |

Kết luận: tìm kiếm local đủ nhanh cho demo (≤ 1,1 s mặc định, ≤ 2,2 s khi bật PRF). Phần chậm còn lại
là gọi Colab qua tunnel (chưa đo, phụ thuộc mạng).

### 1.3 Còn thiếu để thành một hệ thống hoàn chỉnh

| # | Thiếu | Bằng chứng trong code | Hệ quả |
|---|---|---|---|
| G1 | API bỏ thông tin khoảnh khắc | `MethodRunner.run()` trả `.frame_rows`; `serve_ui.search()` nhánh v2 trả `encode_ms: 0` và chỉ metadata frame | UI không hiện được đầu/cuối khoảnh khắc, các cảnh đã khớp, PRF có chạy không |
| G2 | Trọng số SigLIP 2 không tác dụng với v2 | `MethodRunner.searcher()` dùng `V2_METHODS[name]` cố định w = 0,5; `weight_siglip` chỉ truyền cho baseline | Không có công tắc "chỉ SigLIP 2 / chỉ BEiT-3" cho cấu hình mặc định |
| G3 | Không có truy vấn bằng ảnh | Không có endpoint | Thiếu một kiểu đầu vào quan trọng (VBS: truy vấn ảnh tốt nhất ở bài khó) |
| G4 | Demo phụ thuộc Colab | `App.runner()` ném lỗi khi không có `--encoder-url`; cache câu chỉ trong RAM | Tunnel chết là không tìm được gì, kể cả câu đã tìm |
| G5 | UI là bàn làm việc nghiên cứu | 15+ phương pháp trong một danh sách, panel gán nhãn và so sánh mù luôn hiện | Rối khi trình bày |
| G6 | Không có kiểm tra vận hành và hướng dẫn chạy | | Không chứng minh được "chạy ổn" |
| G7 | (Tuỳ chọn) Tải ảnh ngoài lên | Notebook chỉ có `/encode` cho chữ | |

### 1.4 Điểm nghẽn và tình trạng

| Điểm nghẽn | Tình trạng |
|---|---|
| Ánh xạ keyframe → video → thời gian | Đã giải (SQLite, `frame_row` liên tục) |
| Đồng bộ ID giữa hai encoder | Đã giải (chung `frame_row`; index chỉ build khi khớp `frame_uid`) |
| Model câu khác model ảnh | Đã giải (`check_models` so revision với manifest) |
| RAM | ~1,7 GiB đo được; không load model nào ở local |
| Keyframe trùng khi hiển thị | Đã giải bằng gộp theo shot và khoảnh khắc |
| Khởi động chậm | 25 s, chấp nhận được; khởi động server trước khi demo |
| Phụ thuộc Colab | **Chưa giải** (G4) |

---

## 2. Tài liệu và kỹ thuật liên quan

Nguồn: PDF trong `D:\Projects\Ref\Paper` và `foundations.md`. Hai bài 2603.02888 và NII-UIT VBS2025
mới đọc 2–3 trang đầu; các bài còn lại dựa trên `foundations.md` (đã đọc trực tiếp khi tổng hợp).

| Nguồn | Kỹ thuật | Ý dùng được |
|---|---|---|
| 2504.08384 (paper A) | Ensemble 2 model (top-50, chia max, cộng có trọng số); rerank láng giềng; tìm đầu/cuối từ frame mốc | Hai model bổ sung nhau; ngữ cảnh thời gian; câu "bắt đầu X, kết thúc Y" |
| 2504.09298 GRAB (paper B) | BEiT-3 + SuperGlobal; ABTS tìm ranh giới; pHash khử trùng | Rerank chỉ bằng vector toàn ảnh; ranh giới là bài toán riêng |
| 2512.12935 | BEiT-3 + SigLIP, min–max rồi cộng có trọng số; beam theo thời gian | Cùng cặp encoder; chuẩn hoá trước khi gộp |
| 2512.12929 MADTempo | Cặp mốc + beam | Truy vấn nhiều sự kiện |
| 2512.13169 DANTE | Quy hoạch động trên chuỗi keyframe | Căn nhiều phần chính xác, rẻ (đã có `alignment.py`) |
| 2603.02888 LLandMark | Gemini tìm ảnh web làm truy vấn ảnh-ảnh; vector DB tách khỏi metadata DB | Truy vấn ảnh-ảnh; tách vector/metadata (dự án làm bằng FAISS + SQLite) |
| NII-UIT @ VBS2025 | LLM mở rộng câu; truy vấn ảnh (cả ảnh sinh); lọc object; tìm thời gian xét cả trước và sau | Nhiều kiểu đầu vào; thời gian hai phía |
| VBS/LSC (`foundations.md` 2.1) | Đáp án thường đã ở top-10/100 mà người dùng bỏ sót; ảnh-ảnh tốt nhất ở bài khó | Giao diện gọn, ít trùng; có ảnh-ảnh |
| Diwan et al. 2211.02178 | Đề xuất theo shot + gộp shot liền kề | Xếp hạng theo khoảnh khắc |
| Vortex 2606.19682 | RRF k = 60 giữa CLIP và SigLIP 2 | Fusion theo hạng, đơn giản |

---

## 3. Tiêu chí sàng lọc và bộ tri thức chọn lọc

**Tiêu chí** (đạt cả bốn mới giữ):

1. **Visual-only:** chỉ dùng vector của SigLIP 2 và BEiT-3; không OCR/ASR/caption/VLM.
2. **Vừa sức đồ án:** cài ≤ 2 ngày, không thêm dịch vụ (DB server, GPU local), không thêm thư viện.
3. **Nhanh, nhẹ:** tìm ≤ ~1 s trên CPU sau khi có vector câu; RAM ≤ 4 GB.
4. **Nối thẳng vào hiển thị:** kết quả ra thành thẻ keyframe/khoảnh khắc.

| Kỹ thuật | 1 | 2 | 3 | 4 | Quyết định |
|---|---|---|---|---|---|
| z-score toàn kho + gộp hai encoder ([1]) | ✓ | ✓ (có sẵn) | ✓ | ✓ | **Mặc định** |
| RRF / max-norm / một encoder | ✓ | ✓ | ✓ | ✓ | Lựa chọn phụ |
| Gộp shot + khoảnh khắc ([2][4][6]) | ✓ | ✓ | ✓ | ✓ | **Mặc định** |
| Căn nhiều cảnh bằng DP, tách câu bằng luật ([3]) | ✓ | ✓ | ✓ (1,1 s với 3 cảnh) | ✓ | **Mặc định** |
| Ảnh-ảnh từ keyframe có sẵn | ✓ | ✓ | ✓ | ✓ | **Làm mới** (S3) |
| PRF trong không gian điểm ([5]) | ✓ | ✓ | ~ (gấp đôi thời gian) | ✓ | Có, **tắt mặc định** |
| Tách câu bằng Gemini | ✓ | ~ (khoá API, điều khoản dữ liệu) | ~ | ✓ | Giữ trong code, không dùng khi demo |
| Tải ảnh ngoài làm truy vấn | ✓ | ~ (sửa notebook) | ✓ | ✓ | **Tuỳ chọn** (S5) |
| SuperGlobal, paper-ensemble | ✓ | ✓ | ✓ | ✓ | Giữ trong code, chỉ hiện ở chế độ Nghiên cứu |
| Rerank VLM (Qwen3-VL) | ✗ | ✗ | ✗ | ~ | **Bỏ** |
| Trừ hub (QB-Norm) | ✓ | ~ | ✓ | ✓ | Bỏ khỏi demo |
| Sinh ảnh (Stable Diffusion), lọc object, OCR | ✗ | ✗ | ✗ | ~ | **Bỏ** |
| Vector DB (Milvus) / MongoDB | ✓ | ✗ | ✓ | ✓ | **Bỏ**: 335k vector vừa RAM |
| Feedback Bayes kiểu SOMHunter | ✓ | ~ | ✓ | ~ | Bỏ |
| Gom nhiều câu vào một phép nhân ma trận | ✓ | ✓ | ✗ (đo: chậm hơn) | ✓ | **Bỏ** |

**Bộ tri thức chọn lọc theo bài toán con:**

- *Gộp hai encoder:* z-score trên toàn kho từng encoder, cộng có trọng số w (mặc định 0,5).
- *Giảm trùng:* điểm shot = max keyframe; khoảnh khắc = dãy shot liền kề cùng video vượt mức nhiễu kỳ
  vọng τ(n); mỗi khoảnh khắc hiện một keyframe đại diện.
- *Câu nhiều cảnh:* tách bằng luật, căn theo thứ tự thời gian bằng DP, phạt khoảng cách theo giây.
- *Truy vấn ảnh:* dùng vector đã lưu của keyframe ở cả hai encoder, đi qua cùng pipeline.
- *Ranh giới:* từ keyframe đầu của shot đầu đến keyframe cuối của shot cuối.

---

## 4. Vận dụng vào hệ thống và các đánh đổi

| Lựa chọn | A | B | Chọn | Lý do |
|---|---|---|---|---|
| Số encoder | Một | Gộp hai | **Gộp hai**, có công tắc một encoder | Thêm ~140 ms; hai model học khác nhau (paper A, 2512.12935); công tắc để so bằng mắt |
| Cách gộp | RRF / chia max | z-score toàn kho | **z-score** | Đằng nào cũng chấm toàn kho nên mean/sd chính xác; khử độ lệch nền và độ phân tán (cosine hai model khác thang); không bỏ frame ngoài top-50 như chia max |
| Đơn vị kết quả | Keyframe | Khoảnh khắc | **Khoảnh khắc** | Hết cảnh một shot chiếm nửa trang; có sẵn đầu/cuối |
| Cách tìm | FAISS top-k | Nhân ma trận toàn kho | **Nhân ma trận** | Cần điểm mọi frame cho z-score và gộp shot; đo 133–144 ms |
| Encode câu | Model ở local | Colab + cache file | **Colab + cache** | Không cần GPU, không tải ~3 GB model; cache cho demo offline |
| Lưu trữ | Vector DB | File + SQLite | **File** | Không thêm dịch vụ |
| Tách câu | Gemini | Luật | **Luật** | Không cần mạng/khoá |
| Máy chủ web | FastAPI | `http.server` hiện có | **Giữ `http.server`** | Đã chạy, đã có test; không thêm dependency |

**Ánh xạ hai paper vào hệ thống:**

```
paper A ensemble          → [1] z-score toàn kho, E = w·z_S + (1−w)·z_B
paper A láng giềng        → [2] gộp theo shot, khoảnh khắc
paper A đầu/cuối + B ABTS → [3] căn nhiều cảnh (DP) + [6] ranh giới theo shot
paper B SuperGlobal       → [5] PRF trong không gian điểm (tuỳ chọn)
giao diện A/B             → UI: lưới khoảnh khắc, dải lân cận, ảnh tương tự
```

---

## 5. Phương án tổng thể

### 5.1 Luồng xử lý

```
OFFLINE (đã xong)
video ─TransNetV2─► keyframe/shot ─► SigLIP 2, BEiT-3 (ảnh) ─► FAISS FP16 + SQLite ─► .npy FP16

ONLINE
câu chữ ─► tách câu (luật) ─► whole + parts ─► QueryVectorStore (.npz) ──thiếu──► server Colab
                                                     │
keyframe đã chọn ─► vector ảnh có sẵn ───────────────┤
                                                     ▼
              [1] điểm toàn kho × 2 encoder ─► z-score ─► E = w·z_S + (1−w)·z_B
              [2] điểm shot = max keyframe ─► khoảnh khắc (shot liền kề > τ(n))
              [3] ≥ 2 cảnh: DP căn theo thứ tự thời gian
              [5] (nếu bật) PRF có cổng
              [4] xếp khoảnh khắc, 1 keyframe đại diện, top-K
              [6] start/end (giây)
                                                     ▼
JSON kết quả (mục 6.3) ─► UI: lưới thẻ khoảnh khắc ─► khung chi tiết ─► "Tìm ảnh tương tự"
```

### 5.2 Cấu hình mặc định

`v2-parts`: w = 0,5, chuẩn hoá z, không trừ hub, đơn vị khoảnh khắc, tách câu bằng luật,
λ = 0,01/s, PRF tắt, top-100. Câu không tách được (một cảnh) thì chạy như `v2-moment`.

> Cập nhật 2026-11-21: mặc định của Demo hiện là `v2-full` = `v2-parts` + độ tương phản (λ_c = 0,5) +
> cửa sổ 300 s giữa các cảnh + tinh chỉnh ranh giới; `v2-parts` thành bản "Cơ bản" trong Tuỳ chỉnh.

### 5.3 Vì sao là phương án này

- Lõi đã có và đã có test; còn lại là nối (G1, G2), thêm một đường vào (G3), làm demo bền (G4–G6).
- Chạy trên CPU local, ~1,7 GiB RAM, tìm 0,3–1,1 s (đo).
- Lấy đúng phần mạnh của hai paper, bỏ phần nặng.
- Dễ bảo vệ: mỗi khối có lý do, có công tắc bật/tắt trước hội đồng, và UI hiện cho người xem thấy hệ
  thống đã tách câu thế nào, PRF có chạy không.

---

## 6. Kế hoạch triển khai chi tiết

### 6.1 Thứ tự và phụ thuộc

```
S0 chốt trạng thái ─► S1 cache + offline ─► S2 API khoảnh khắc ─► S3 ảnh tương tự ─► S4 UI demo ─► S6 smoke + tài liệu
                          │                                                                    ▲
                          └─► (cần Colab một lần) làm nóng cache câu demo ─────────────────────┘
S5 tải ảnh ngoài: tuỳ chọn, sau S4
```

| Giai đoạn | Ước lượng | Cần Colab? |
|---|---|---|
| S0 | 0,25 ngày | Không |
| S1 | 0,5 ngày | Không (test dùng `stub_server`) |
| S2 | 0,5 ngày | Không |
| S3 | 0,5 ngày | Không |
| S4 | 1–1,5 ngày | Không (dùng cache hoặc ảnh tương tự) |
| S6 | 0,5 ngày | Một lần, để làm nóng cache |
| S5 (tuỳ chọn) | 1 ngày | Có |
| **Tổng** | **~3,5 ngày** (+1 nếu làm S5) | |

Mỗi giai đoạn kết thúc bằng bốn lệnh của `AGENTS.md` xanh và (khi bạn đồng ý) một commit riêng.

### 6.2 S0. Chốt trạng thái hiện tại

- **Vì sao:** nhánh `feat/embedding-retrieval` đang có nhiều file chưa commit (`pipeline.py`,
  `methods.py`, 13 file test mới...). Sửa chồng lên sẽ khó xem lại và khó quay lui.
- **Việc:** bạn quyết định commit phần hiện có (một hoặc vài commit theo chủ đề) trước khi bắt đầu S1.
  Kiểm tra `git status` không có dữ liệu BTC, token, cache trong danh sách sẽ commit
  (`output/`, `reports/`, `tmp/` cần xem riêng).
- **Xong khi:** `git status` sạch phần code; 221 test xanh.

### 6.3 S1. Cache vector câu và chế độ offline (G4)

**File sửa:** `scripts/serve_ui.py`, `src/multimedia_video_rag/retrieval/query_vectors.py`,
`tests/test_ui_server.py`.

**Việc:**

1. `serve_ui.py` thêm tham số:
   - `--query-cache` (mặc định `artifacts/cache/query-vectors.npz`);
   - `--offline`: không cần `--encoder-url`, chỉ đọc cache.
   Không có `--encoder-url` mà cũng không có `--offline` thì giữ hành vi cũ (UI mở, tìm bị từ chối).
2. `App.__init__`: `self.vectors = QueryVectorStore(args.query_cache, manifest, source=self.encoder)`
   (`self.encoder` là `None` khi offline). `encoder_status`: `online (...)`, `offline (cache N câu)`.
3. `App.runner()`: tạo `MethodRunner(index, scorer, self.vectors, structurer=...)`; chỉ từ chối khi không
   có encoder **và** không `--offline`.
4. Nhánh fusion trong `App.search()` đang gọi `self.encoder.encode(text)`: đổi thành
   `self.vectors.vectors([text])[normalize_text(text)]` để mọi phương pháp dùng chung cache.
5. `QueryVectorStore.vectors()`: thêm `threading.Lock` quanh đoạn đọc/ghi (server là
   `ThreadingHTTPServer`). Khoá giữ cả lúc chờ Colab, chấp nhận được với một người dùng.
6. `QueryVectorStore.health()` khi file chưa có và không có source: `App` bắt lỗi, báo
   `offline (cache trống)` thay vì dừng chương trình.
7. Thông báo lỗi khi câu chưa có trong cache: "Câu này chưa có trong cache; chạy lại với
   `--encoder-url` để encode". Trả HTTP 400 (đã có cơ chế `ValueError` → 400).

**Test mới (`tests/test_ui_server.py`):**

- `test_offline_search_reads_the_query_cache`: App với `stub_server` tìm "a red car" (ghi cache); App
  mới `encoder_url=None, offline=True` cùng cache → cùng `row` của kết quả.
- `test_offline_refuses_an_uncached_query`: câu mới → `ValueError` có chữ "cache".
- `test_cache_file_survives_restart`: file `.npz` tồn tại, `load_query_vectors` đọc lại được và
  `check_models` qua.

**Xong khi:** ba test xanh; chạy tay: tìm một câu khi có Colab, tắt server, chạy lại với `--offline`,
câu đó vẫn ra kết quả.

**Rủi ro:** file `.npz` hỏng nếu tắt máy giữa lúc ghi → đã ghi `.partial` rồi `replace`. Revision model
đổi → `check_models` từ chối, xoá file cache và encode lại.

### 6.4 S2. API trả khoảnh khắc và trọng số cho v2 (G1, G2)

**File sửa:** `src/multimedia_video_rag/retrieval/methods.py`, `pipeline.py` (nhỏ),
`scripts/serve_ui.py`, test.

**Việc:**

1. `methods.MethodRunner`:
   - thêm `weight_siglip` vào khoá cache searcher và vào `with_limit(...)` (đổi thành
     `replace(config, limit=..., collapse_shots=..., weight_siglip=...)`), để v2 nhận trọng số từ UI;
   - thêm `run_detail(name, text, task, limit, collapse, weight_siglip) -> V2Result | None`: v2 trả
     nguyên `V2Result`, baseline trả `None`. `run()` giữ nguyên (các script đánh giá đang dùng).
2. `serve_ui.App.search()`:
   - đo `encode_ms` thật: gọi `self.vectors.vectors(runner.texts_for(method, text))` trước, rồi mới
     `run_detail` (lúc đó vector đã trong cache nên `search_ms` chỉ là tìm kiếm);
   - ghép thông tin khoảnh khắc vào từng kết quả.
3. Hợp đồng JSON của `/api/search` (trường mới in đậm; baseline để `null`):

```json
{
  "results": [
    {
      "row": 123456, "video_id": "L21_V001", "frame_uid": "...", "time": 83.2,
      "clock": "0:01:23", "shot": 41, "image": true,
      "moment": {"start": 80.0, "end": 98.4, "start_clock": "0:01:20",
                 "end_clock": "0:01:38", "score": 7.31, "parts": [0, 2]}
    }
  ],
  "query": {"whole": "...", "parts": ["...", "...", "..."], "prf_applied": false,
            "method": "v2-parts", "weight_siglip": 0.5},
  "encode_ms": 412, "search_ms": 1031
}
```

`moment.parts` là chỉ số trong `query.parts` của các cảnh đã khớp trong khoảnh khắc đó (từ
`Moment.parts`). `v2-z` (đơn vị keyframe) không có `spans` → `moment: null`.

**Test mới:**

- `test_v2_search_returns_moments`: `v2-moment` → mọi kết quả có `moment`, `start ≤ time ≤ end`.
- `test_v2_parts_reports_the_parts`: câu "a man in a red shirt runs along the road, then a dog jumps
  over a small fence" → `query.parts` dài 2 (mỗi phần ≥ `MIN_WORDS` = 4 từ, nếu không bộ tách gộp lại).
- `test_weight_reaches_v2`: `weight_siglip = 1.0` cho `v2-moment` ra cùng thứ tự như chỉ dùng z của
  SigLIP 2 (so với `MomentSearcher` dựng tay với `V2Config(weight_siglip=1.0)`).
- `test_baseline_has_no_moment`: `rrf` → `moment is None`, vẫn có `rank`.

**Xong khi:** test xanh; `curl`/trình duyệt gọi `/api/search` thấy đủ trường.

**Rủi ro:** test cũ `test_non_fusion_baselines_search` kiểm `"rank" not in` → vẫn đúng vì chỉ thêm trường
`moment`. Script đánh giá dùng `run()` → không đổi chữ ký.

### 6.5 S3. Tìm ảnh tương tự từ một keyframe (G3)

**File sửa:** `pipeline.py`, `methods.py`, `serve_ui.py`, test.

**Việc:**

1. `pipeline.MomentSearcher`:
   - tách đoạn tính `spans` cuối `search_query` thành `_result(listed, parts, prf_applied)` để dùng lại;
   - thêm `search_frame(row: int, exclude_shot: bool = True) -> V2Result`:
     vector truy vấn = `self.scorer.matrices[m][row].astype(np.float32)` cho mỗi encoder →
     `self.evidence(...)` → nếu `exclude_shot`, gán điểm các keyframe cùng shot với `row` bằng
     `evidence.min()` → `self._rank(evidence, (), {})` → (PRF nếu config bật) → `_result`.
2. `MethodRunner.similar(row, limit, weight_siglip)`: luôn dùng cấu hình `v2-moment` (ảnh không có
   "cảnh").
3. Endpoint `POST /api/similar` body `{"row": int, "limit": int, "exclude_shot": bool,
   "weight_siglip": float}` → cùng dạng JSON với `/api/search`, `query` = `{"row": ..., "video_id":
   ..., "clock": ...}`, `encode_ms = 0`. **Không cần encoder** nên chạy được cả khi offline.
4. Kiểm tra đầu vào: `0 ≤ row < frame_count`, nếu sai → 400.

**Test mới:**

- `test_similar_without_exclusion_ranks_the_source_shot_first`.
- `test_similar_excludes_the_source_shot`: không kết quả nào cùng `(video, shot)` với `row`.
- `test_similar_works_offline`: App `--offline` với cache rỗng vẫn trả kết quả.
- `test_similar_rejects_a_bad_row`.

**Xong khi:** test xanh; từ UI (sau S4) bấm "Tìm ảnh tương tự" ra lưới mới trong < 1 s.

**Rủi ro:** điểm ảnh-ảnh lớn hơn nhiều so với chữ-ảnh → không ảnh hưởng vì z-score chuẩn hoá theo
từng truy vấn. Cảnh lặp (phòng thu tin tức, logo) sẽ ra nhiều video giống nhau → đúng bản chất của
truy vấn ảnh, không sửa.

### 6.6 S4. Giao diện demo (G5)

**File sửa:** `src/multimedia_video_rag/retrieval/ui.html`, `serve_ui.py` (`/api/info`).

**Việc:**

1. `/api/info` trả thêm `demo_methods` = `["v2-parts", "v2-moment", "v2-prf", "rrf"]` và
   `default_method = "v2-parts"`.
2. Công tắc **Demo | Nghiên cứu** trên header (nhớ bằng `localStorage`, bọc try/catch, mặc định Demo).
   - Demo: ẩn hàng câu đánh giá, hàng so sánh mù, nút "Đánh dấu là đáp án"; danh sách phương pháp
     chỉ gồm `demo_methods`.
   - Nghiên cứu: giữ nguyên giao diện hiện tại.
3. Hàng điều khiển ở chế độ Demo:
   - ô câu (giữ Enter để tìm);
   - **Encoder**: `Cả hai` (w = 0,5) / `Chỉ SigLIP 2` (w = 1) / `Chỉ BEiT-3` (w = 0), gửi
     `weight_siglip`;
   - **Mở rộng kết quả (PRF)**: bật thì dùng `v2-prf`, tắt thì `v2-parts`;
   - "Tuỳ chỉnh" (thu gọn): chọn phương pháp, số kết quả.
4. Dòng trạng thái: `100 khoảnh khắc · encode 412 ms · tìm 1031 ms · tách 3 cảnh: (1) … (2) … (3) …
   · PRF: không chạy`.
5. Thẻ kết quả: ảnh, `#hạng`, `video_id`, giờ; dòng `0:01:20 – 0:01:38 (18 s)` khi có `moment`; nhãn
   `khớp 2/3 cảnh` khi câu có nhiều cảnh.
6. Khung chi tiết (đã có): thêm
   - dòng khoảnh khắc (đầu–cuối);
   - trong dải lân cận, viền màu cho keyframe nằm trong `[start, end]`;
   - nút **Tìm ảnh tương tự** → `POST /api/similar` → đóng khung, hiện lưới mới, trạng thái
     "Ảnh tương tự với L21_V001 · 0:01:23";
   - nút **← Quay lại kết quả trước** (giữ một mức kết quả trước trong bộ nhớ).
7. Lỗi hiển thị rõ: chưa có trong cache khi offline, server Colab không trả lời, câu rỗng.
8. Không thêm thư viện; giữ màu và dark mode sẵn có; chạy được ở chiều rộng điện thoại (đã có media
   query).

**Xong khi (kiểm tra tay, ghi vào `docs/demo.md`):**

- [ ] Mở trang ở chế độ Demo, chỉ thấy các điều khiển trên.
- [ ] Câu một cảnh → lưới khoảnh khắc có đầu–cuối.
- [ ] Câu ba cảnh có "then" → trạng thái hiện 3 cảnh, thẻ có nhãn khớp x/3.
- [ ] Đổi Encoder sang "Chỉ BEiT-3" → kết quả đổi.
- [ ] Bấm thẻ → khung chi tiết, dải lân cận có viền khoảnh khắc.
- [ ] "Tìm ảnh tương tự" → lưới mới; "Quay lại" → lưới cũ.
- [ ] Chuyển sang Nghiên cứu → các panel cũ còn đủ và chạy.
- [ ] Tắt server Colab, chạy `--offline`: câu đã cache vẫn chạy, câu mới báo lỗi dễ hiểu.

**Rủi ro:** `ui.html` một file, sửa nhiều dễ vỡ phần nghiên cứu → viết phần Demo thành các hàm riêng
(`renderMomentGrid`, `similar`), dùng lại `openFrame` thay vì viết lại; chạy lại checklist trên ở cả
hai chế độ.

### 6.7 S5 (tuỳ chọn). Tải ảnh ngoài lên làm truy vấn (G7)

**Chỉ làm nếu bạn cần; S3 đã đủ cho truy vấn ảnh trong kho.**

**File sửa:** `notebooks/retrieval/query-encoder-server.ipynb`, `remote_encoder.py`, `serve_ui.py`,
`ui.html`, test.

**Việc:**

1. Notebook: thêm `POST /encode_image` nhận `{"images": [base64 JPEG/PNG]}` (≤ 8 ảnh, ≤ 2 MB/ảnh),
   tiền xử lý **chép nguyên** từ `notebooks/ingestion/ingest-visual-siglip2-so400m.ipynb` và
   `ingest-visual-beit3-large-coco-retrieval.ipynb` (cùng model ID, revision, kích thước 384,
   chuẩn hoá), trả cùng metadata như `/encode`. Giữ đúng quy tắc notebook của `AGENTS.md` (không output,
   chạy độc lập, ghi model ID/revision); chạy `scripts/check_notebooks.py`.
2. `RemoteEncoder.encode_image(data: bytes) -> dict[str, np.ndarray]`, dùng lại `parse_vectors`.
3. `MomentSearcher.search_vectors(vectors)` (phần chung với `search_frame`), endpoint
   `POST /api/search_image` (JSON base64), nút tải ảnh trên UI.

**Kiểm tra đúng tiền xử lý (bắt buộc):** encode một keyframe có sẵn trong kho qua `/encode_image`;
cosine với vector đã lưu của chính keyframe đó phải ≥ 0,99 ở cả hai encoder. Thấp hơn là tiền xử lý
lệch so với lúc ingest.

**Rủi ro:** lệch tiền xử lý (kiểm tra trên); ảnh lớn làm chậm tunnel → giới hạn kích thước ở client.

### 6.8 S6. Kiểm tra vận hành và tài liệu (G6)

**File mới/sửa:** `scripts/smoke_demo.py`, `docs/demo.md`, `docs/project-status.md`,
`docs/plans/architecture-v2.md` (ghi chú), docstring `pipeline.py` nếu cần.

**Việc:**

1. Bộ câu demo **tự viết** 15–20 câu tiếng Anh (không dùng câu của BTC), lưu
   `artifacts/demo/demo-queries.txt` (không commit nếu lấy ý từ đề): ~10 câu một cảnh, ~5 câu có
   "then", vài câu ngắn 3–5 từ.
2. Làm nóng cache: chạy server với `--encoder-url`, `smoke_demo.py --encode` encode cả bộ câu một lần.
3. `scripts/smoke_demo.py --index indexes/dev --query-cache ... --queries ... [--max-ms 3000]`, chạy
   **offline**, mỗi câu × (`v2-parts`, `v2-moment`, `rrf`):
   - có ≥ 1 kết quả, `row` không trùng;
   - mỗi khoảnh khắc: `start ≤ end`, keyframe đại diện nằm trong `[start, end]` và cùng video;
   - `search_ms ≤ --max-ms`;
   - `similar` trên kết quả top-1 chạy được.
   In bảng (câu, phương pháp, số kết quả, ms); có lỗi thì thoát mã 1. Đây là kiểm tra vận hành, không
   phải đánh giá chất lượng.
4. `docs/demo.md` (runbook):
   - chuẩn bị: tải ảnh, cache `.npy`, chạy notebook encoder, làm nóng cache;
   - lệnh khởi động có/không Colab;
   - checklist S4;
   - xử lý sự cố (mục 7).
5. Đồng bộ tài liệu với code:
   - `architecture-v2.md` ghi điểm shot hiện dùng **max** (plan đang ghi LSE_β);
   - ghi bước chuẩn hoá lại sau khi gộp;
   - `project-status.md` thêm các phần mới, ghi bỏ VLM/hub khỏi phạm vi đồ án.

**Xong khi:** `smoke_demo.py` thoát 0 ở chế độ offline; bốn lệnh kiểm tra của `AGENTS.md` xanh; làm
theo `docs/demo.md` từ máy vừa khởi động lại chạy được demo.

### 6.9 Ngoài phạm vi (đã quyết)

- OCR, ASR, caption, rerank VLM, lọc object, sinh ảnh.
- Benchmark: R@k, MRR, gán nhãn, so sánh mù (code vẫn giữ, không làm thêm).
- Vector DB, Docker, triển khai lên mạng.
- Tối ưu tốc độ thêm (đã đủ nhanh theo số đo).

### 6.10 Cấu trúc file sau khi xong

```
scripts/
  serve_ui.py        # --query-cache, --offline, /api/search (moment), /api/similar
  smoke_demo.py      # mới
src/multimedia_video_rag/retrieval/
  query_vectors.py   # + khoá luồng
  methods.py         # + run_detail(), similar(), weight cho v2
  pipeline.py        # + search_frame(), _result()
  ui.html            # + chế độ Demo
tests/
  test_ui_server.py  # + test S1–S3
docs/
  demo.md            # mới
  plans/system-build-plan.md
artifacts/            # không commit
  cache/query-vectors.npz
  demo/demo-queries.txt
```

---

## 7. Rà soát rủi ro và mẹo giữ hệ thống chạy mượt

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| Colab/tunnel chết khi demo | Lỗi 502 | Chạy `--offline` với cache đã làm nóng (S1, S6); ảnh tương tự vẫn chạy |
| URL tunnel đổi mỗi phiên | Không kết nối | Truyền `--encoder-url` mới, không sửa code |
| Lệch thang điểm hai encoder | Một encoder lấn át | z-score toàn kho; công tắc một encoder để kiểm tra |
| Server encoder khác revision | Lỗi khi khởi động | `check_models` từ chối; dùng đúng notebook trong repo |
| Khởi động lâu (25 s) | Trang chưa mở được | Khởi động server trước buổi demo |
| RAM | Máy chậm | ~1,7 GiB; đóng ứng dụng nặng |
| PRF chậm (2,1 s với câu ba cảnh) | Chờ lâu | Tắt mặc định |
| Tách câu bằng luật sai (đại từ "he/she" không được thay) | Khoảnh khắc lạ với câu dài | Viết câu demo mỗi cảnh đủ nghĩa; chuyển sang `v2-moment` |
| Câu dài hơn 64 token bị cắt | Chi tiết cuối câu bị bỏ | Câu demo ≤ 45 từ (giới hạn `MAX_WORDS` của bộ tách) |
| UI và API lệch tên trường | `undefined` trên thẻ | Hợp đồng JSON ở 6.4 được test cố định |
| Sửa UI làm vỡ chế độ Nghiên cứu | Nút cũ không chạy | Checklist S4 chạy ở cả hai chế độ |
| Nhiều request cùng lúc ghi cache | File hỏng | Khoá trong `QueryVectorStore` + ghi `.partial` rồi `replace` |
| Commit nhầm dữ liệu | Có `.npz`, ảnh, câu BTC trong commit | `artifacts/`, `data/`, `indexes/` không commit; xem `git status` trước mỗi commit |

---

## 8. Giả định và điều cần xác nhận

**Giả định:**

1. Máy demo là chính laptop này (Windows, CPU, ≥ 8 GB RAM).
2. Câu truy vấn khi demo là câu tiếng Anh tự viết.
3. Có Colab lúc chuẩn bị; lúc demo có thể không có.
4. Không cần xuất file nộp bài theo định dạng AIC.

**Cần bạn xác nhận:**

1. Commit phần đang có trước khi bắt đầu (S0)? Gộp hay chia commit?
2. Có làm S5 (tải ảnh ngoài lên) không?
3. Hạn nộp đồ án, để quyết định cắt S5 hay rút gọn S4.
4. Có cần giữ chế độ Nghiên cứu trong UI (để chụp hình cho báo cáo) không? Kế hoạch đang giữ.

---

## 9. Checklist 3 việc làm ngay

1. **S0:** xem `git status`, commit phần code đang có (sau khi bạn đồng ý), 221 test xanh.
2. **S1:** `QueryVectorStore` vào `serve_ui.py` + `--offline` + khoá luồng, ba test mới.
3. **S2:** `run_detail()`, trọng số cho v2, `/api/search` trả `moment`, `query`, `encode_ms` thật,
   bốn test mới.
