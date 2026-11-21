# Nền tảng nghiên cứu: kế thừa hai paper và cơ sở cho kiến trúc mới

> Ngày tổng hợp: 2026-10-04. Nguồn: đọc trực tiếp hai paper xuất phát và các công trình được dẫn
> (arXiv HTML/PDF, mã nguồn chính thức khi có), cộng bốn khảo sát chuyên đề (khối nền của hai paper,
> hệ thống VBS/LSC/AIC, mô hình text–video, nền tảng toán học). Chỉ giữ những gì có bằng chứng hoặc
> có lập luận chặt. Mục ghi **[chưa kiểm chứng]** là chưa đối chiếu được với nguồn gốc. Các số liệu là
> số do tác giả công bố trên dữ liệu của họ, không phải số đo trên dữ liệu AIC của dự án.

## Mục lục

1. Hai paper xuất phát: đọc lại thật kỹ
2. Các hệ thống truy vấn video khác: điều gì đã được đo
3. Mô hình và cơ chế khả thi trong ràng buộc của dự án
4. Nền tảng toán học: các kết quả dùng được
5. Bản đồ liên kết: vấn đề → bằng chứng → nguyên lý
6. Khoảng trống chưa ai đo
7. Bài học tự rút ra từ CEA

---

## 1. Hai paper xuất phát: đọc lại thật kỹ

### 1.1 Bối cảnh thật của hai paper

| | 2504.08384 (Tran et al.) | 2504.09298 GRAB (Nguyen-Nhu et al.) |
|---|---|---|
| Nơi công bố | CVPR 2025 Workshop IViSE (Interactive Video Search and Exploration) | Cùng workshop |
| Dữ liệu của workshop | V3C1 (7.475 video, ~1.000 giờ), không phải dữ liệu AIC | như bên trái |
| Nhóm | AI VIETNAM; hai nhóm tác giả trùng nhau nhiều | như bên trái |
| Mã nguồn | Không công bố | Không công bố |
| Đánh giá | Chỉ định tính: một ví dụ KIS, một ví dụ QA | Chỉ định tính (ví dụ: mục tiêu từ hạng 6 lên hạng 3 sau rerank) |
| Được đánh giá lại về sau | Không paper nào đánh giá định lượng | Không paper nào đánh giá định lượng |

Hai paper là **hệ thống tương tác**: người dùng gõ câu, xem lưới top-100, chọn frame mốc, rồi
tinh chỉnh ranh giới khoảnh khắc. Hệ quả: mọi thành phần của chúng **chưa có số liệu chứng minh**.
Muốn kế thừa đúng thì phải dựng lại trung thực rồi tự đo.

### 1.2 Bộ khung chung (cả hai paper cùng theo)

```
OFFLINE   TransNetV2 → 4 keyframe/shot → khử trùng lặp → embedding toàn ảnh → FAISS
ONLINE    câu → vector → top-K → [gộp nhiều model] → [rerank] → top-100 cho người xem
          → người chọn frame mốc → [tìm theo thời gian: đầu/cuối khoảnh khắc] → QA bằng mắt người
```

Đây là bộ khung mà kiến trúc mới kế thừa. Cái mới không phải là bỏ khung, mà là thay từng
heuristic bằng cơ chế có cơ sở và đo được.

### 1.3 Paper A: 2504.08384 "Unified Framework for Multi-Granularity Models and Temporal Reranking"

| Khối | Cách làm | Ý tưởng tốt đáng học | Giả định ngầm / chỗ thiếu |
|---|---|---|---|
| Keyframe | TransNetV2, 4 frame cách đều mỗi shot, công thức K_{a+⌊i(b−a)/3⌋}, i = 0..3 (gồm cả 2 frame biên) | Đơn vị nội dung theo shot, gọn kho | Frame biên dễ dính lỗi chuyển cảnh dần; shot ngắn cho chỉ số trùng |
| Khử trùng lặp | Cosine > 0,9 với bất kỳ frame nào cùng shot thì xoá | Giảm dư thừa | Không nói dùng encoder nào, giữ frame nào; xoá khỏi index làm mất láng giềng thời gian |
| Ensemble (Alg. 3) | Mỗi model lấy top-50, chia điểm cho điểm cao nhất của danh sách, nhân trọng số (tổng = 1), cộng trên hợp hai danh sách | **Hai model có thể bổ sung nhau** (CLIP "thô", BEiT-3 "chi tiết") | Chia cho max khử thang nhưng không khử độ lệch nền và độ phân tán; frame ngoài top-50 của một model bị coi là 0 (biến gộp thành bỏ phiếu); trọng số và biến thể CLIP không nêu; tuyên bố bổ sung chỉ dựa trên một ví dụ |
| Rerank láng giềng (Alg. 2) | Điểm của frame = tổng điểm các frame láng giềng | **Ngữ cảnh thời gian làm xếp hạng ổn định hơn** | Láng giềng theo thời gian hay theo đặc trưng? Kích thước cửa sổ? Điều kiện `None`? Mã giả nối thêm láng giềng vào danh sách đang duyệt (lỗi lan truyền); tổng không chuẩn hoá làm frame ở mép video/shot thiệt |
| Thứ tự khối | Hình 1: rerank trước, ensemble sau | | |
| Tìm theo thời gian (Alg. 4) | Từ frame mốc, đi sang trái với câu 1 (tối đa 20 frame hoặc đến khi điểm < ngưỡng), sang phải với câu 2; chọn cặp có tổng điểm cao nhất với khoảng cách ≤ gap_C | **Câu mô tả thường có dạng "bắt đầu khi X, kết thúc khi Y"**, người dùng thấy tự nhiên | Ngưỡng, gap_C, cách cộng điểm không nêu; giả định frame mốc đúng |
| QA | Người xem chuỗi frame trong khoảnh khắc và tự trả lời | Tách "tìm bằng chứng" và "trả lời" | |

### 1.4 Paper B: 2504.09298 GRAB

| Khối | Cách làm | Ý tưởng tốt đáng học | Giả định ngầm / chỗ thiếu |
|---|---|---|---|
| Keyframe | Như paper A | | |
| Khử trùng lặp | pHash 64 bit, trùng nếu Hamming ≤ N(1−τ) = 12,8 (τ = 0,8), giữ một đại diện mỗi cụm | Rẻ, không cần GPU | Cách gom cụm không nêu (gom theo thành phần liên thông sẽ nối chuỗi) |
| Tìm kiếm | BEiT-3 + FAISS top-M | | Chỉ một model |
| Rerank SuperGlobal | Làm mịn vector của ứng viên bằng láng giềng (p = 1), mở rộng câu bằng max (p → ∞); S1 = câu·ứng-viên-đã-mịn, S2 = câu-mở-rộng·ứng-viên; điểm cuối = (S1+S2)/2 | **Rerank chỉ dùng vector toàn ảnh, rẻ** | Công thức (4) là GeM **không gian** của Radenović bị dán nhãn lại thành gộp láng giềng; β, K, M không nêu; không bàn tới việc câu truy vấn là chữ chứ không phải ảnh |
| ABTS | Tách câu thành hai câu con cho mốc đầu/cuối; từ frame mốc dò lùi tìm mốc đầu, dò tiến tìm mốc cuối, trong cửa sổ 10/15/20 s; điểm c_i = λs·s_i + λt·t_i với độ ổn định t_i = 1 − min(1, 2σ(tương đồng với láng giềng)) | **Ranh giới khoảnh khắc nên tránh frame nhiễu** | λs, λt, |N_i| không nêu; trích dẫn cho độ ổn định là chỗ trống "[Repeat Temporal Stability]"; xem 1.6 |
| Giao diện | Chọn frame mốc, khám phá trước/sau, chọn ranh giới, ghi đáp án QA | Quy trình người–máy rõ ràng | |

### 1.5 SuperGlobal gốc (Shao et al., ICCV 2023, arXiv 2308.06954) và mã chính thức

Đọc paper gốc và mã (`MDescAug.py`, `RerankwMDA.py`):

- **Phần gộp đặc trưng** (GeM+, Regional-GeM, Scale-GeM, chỉnh ReLU) cần bản đồ đặc trưng không gian
  của CNN. **Không chuyển được** sang SigLIP 2 / BEiT-3 vì ta chỉ có vector toàn ảnh.
- **Phần rerank**: top-M = 400, K = 9 láng giềng, β = 0,15 (là hệ số nhân, không phải số mũ):

  ```
  g_dr = (g_d + Σ_{i=1..K} (g_d·g_i)·β·g_i) / (1 + Σ_{i=1..K} (g_d·g_i)·β)
  ```

- **Mã chính thức khác paper** ở ba chỗ: láng giềng chỉ tìm trong ma trận M×M của ứng viên, không gồm
  câu truy vấn, không chuẩn hoá lại; vector mở rộng = max từng chiều trên các vector đã mịn của top-10
  theo S1; **S2 = g_qe·g_dr** (so với vector đã mịn, không phải g_d như paper viết).
- **Hiệu quả công bố** (ảnh-sang-ảnh, ROxford/RParis): ROxf-Hard 72,1 → 80,2 mAP; tốn 0,04–0,05 ms mỗi
  truy vấn. Không có ablation cho K, β, M, S1 hay S2 riêng.
- **Khi truy vấn là chữ:** S2 thành điểm ảnh–ảnh (thang 0,5–0,9) cộng thẳng với S1 chữ–ảnh (SigLIP
  thường 0,1–0,2) nên S2 lấn át, biến bước rerank thành pseudo-relevance feedback; max từng chiều trên
  vector có dấu phụ thuộc hệ trục tuỳ ý.

**Bản cài đặt `superglobal-beit3` hiện có trong repo không trùng với paper hay mã gốc** (trung bình
không trọng số K+1 láng giềng, có đưa câu truy vấn vào phép max). Phải làm lại thành hai bản: đúng mã
gốc, và bản sửa cho truy vấn chữ.

### 1.6 Phân tích ABTS (lỗi logic)

1. Ba cửa sổ lồng nhau và c_i không phụ thuộc cửa sổ, nên max trên {10, 15, 20} s **bằng** max trên cửa
   sổ 20 s: vòng lặp nhiều cửa sổ không có tác dụng.
2. t_i ∈ [0, 1] gần 1 trong shot, còn s_i (nhất là SigLIP) chỉ dao động ~0,05: với λ cỡ nhau, độ ổn
   định lấn át độ khớp.
3. σ thấp trong shot, cao ở điểm cắt, nên ABTS **đẩy ranh giới ra xa điểm cắt cảnh**, trong khi ranh
   giới khoảnh khắc thường trùng điểm cắt: ngược với lý do paper đưa ra.
4. Với |N_i| = 2 thì σ = |a − b|/2, suy biến.

### 1.7 DANTE (arXiv 2512.13169, đọc trực tiếp): hậu duệ cùng hệ sinh thái

- AIC 2025 (đội AIO_Owlgorithms, xếp loại TRAKE "Outstanding"); BEiT-3 trong Milvus, TransNetV2, 4
  keyframe/shot cùng công thức; thêm OCR Gemini và viết lại câu bằng GPT-4o-mini.
- Quy hoạch động: DP[i,t] = S[i,t] + max_{τ<t}(DP[i−1,τ] − λ(t−τ)), λ ∈ [0,001; 0,01], **đơn vị là chỉ số
  keyframe**, điểm là cosine thô. Phạt tuyến tính **thu gọn** thành λ·(t_N − t_1): chỉ phạt độ dài toàn
  chuỗi.
- Không chuẩn hoá điểm theo sự kiện, không hiệu chỉnh độ dài video. Không có số liệu đánh giá.
- Dẫn hai paper xuất phát chỉ như "phương pháp chuẩn có độ trễ cao", không dùng lại thành phần nào.

### 1.8 Tinh hoa đáng kế thừa

1. **Shot là đơn vị nội dung** (TransNetV2 + keyframe theo shot). Đã có trong dữ liệu của dự án.
2. **Nhiều model bổ sung nhau.** Giữ ý tưởng, thay cách gộp.
3. **Ngữ cảnh thời gian ổn định xếp hạng.** Giữ ý tưởng, thay tổng láng giềng bằng gộp có cơ sở.
4. **Rerank chỉ bằng vector toàn ảnh, rẻ.** Giữ, sửa cho truy vấn chữ.
5. **Câu mô tả có cấu trúc đầu–cuối.** Tổng quát hoá thành chuỗi nhiều phần có thứ tự.
6. **Ranh giới khoảnh khắc là bài toán riêng** sau khi đã tìm đúng vùng.
7. **Tách tìm bằng chứng khỏi việc trả lời (QA)**, và quy trình người–máy rõ ràng.

---

## 2. Các hệ thống truy vấn video khác: điều gì đã được đo

### 2.1 VBS/LSC (2020–2026)

- **Cơ chế tiêu biểu:**
  - SOMHunter/CVHunter: truy vấn thời gian D(f) = d₁(f)·min_{k=1..4} d₂(f+k), điểm exp(−p·D);
    feedback Bayes nhân dồn s_i ← s_i·Π e^{−d(i,p)/σ} / (e^{−d(i,p)/σ} + Σ_{shown} e^{−d(i,o)/σ}), σ = 0,1–0,25.
  - VISIONE: chia video theo khoảng cố định, ghép kết quả của hai câu nếu gần nhau về thời gian.
  - vitrivr: nối với kết quả tốt nhất của phần sau trong khoảng thời gian người dùng đặt, chuẩn hoá theo
    số phần.
- **Số liệu đo được:**
  - VBS 2022: theo từng câu chữ đã gõ, chỉ 7–11% đặt đáp án trong top-10; **33–67% đặt ngoài hạng
    1000**. Câu dài hơn xếp hạng tốt hơn (p ≤ 0,04 ở 3/4 đội).
  - Đánh giá lại VBS 2022 (IJMIR 2024): mAP ở mức video của câu chữ ban đầu 0,108–0,183; với bài khó,
    viết lại câu tăng từ 0,004–0,011 lên 0,024–0,039; **truy vấn bằng ảnh tốt nhất** (0,053–0,129).
  - Feedback mô phỏng (Ma & Ngo, ICMR 2025, arXiv 2505.15128): Recall@1 sau 7 vòng: hiển thị ngẫu
    nhiên 0,231, PicHunter 0,495, phương pháp của họ 0,547.
  - Gộp hai CLIP (Memento, LSC 2022, 24 chủ đề): Hit@1 20,8% → 29,2%, nhưng trọng số chọn trên chính
    24 chủ đề đó, bằng chứng yếu.
- **Lỗi lặp lại:** đáp án đã ở top-10/100 mà người dùng không thấy; CLIP nhạy với cách viết (cả dấu
  chấm); cụm ảnh gần giống nhau rất lớn (tương tự cảnh phòng thu trong tin tức); chi tiết nhỏ (đếm, vật
  nhỏ); khái niệm đặc thù văn hoá.

### 2.2 Các hệ thống AIC (2023–2026)

| Paper | Encoder | Gộp / rerank | Thời gian | Đánh giá |
|---|---|---|---|---|
| 2512.12935 | BEiT-3 + SigLIP | min–max rồi cộng có trọng số; BLIP-2 ITM | beam, Σ s_i·e^{−0,01Δt} | 76,4/88, không ablation |
| MADTempo 2512.12929 | CLIP-LAION | | cặp mốc + beam | 75,4 |
| Vortex 2606.19682 | CLIP DFN + SigLIP 2 | RRF k = 60; Rocchio | S(cur) + max S(trước) + max S(sau), không cửa sổ | 79,6/88, bị nhiễu do đổi module giữa các vòng |
| MERVIN 2605.16120 | Perception Encoder | | bỏ cặp sai thứ tự hoặc cách > 5 phút | 79/88 |
| DANTE 2512.13169 | BEiT-3 | | quy hoạch động chính xác | định tính |
| RAPID 2501.16303 | CLIP L/14 | | | MRR 0,324 → 0,388 nhờ viết lại câu bằng GPT-4o (500 câu tự viết) |

Thang chấm sơ tuyển AIC 2025: mỗi câu tối đa 100 kết quả, điểm câu = trung bình của R@{1, 5, 20, 50,
100}. Hàm `aic_score` trong repo tương đương công thức này. Các đội công bố đạt 75–80/88: khác biệt
quá nhỏ để kết luận. **Không hệ thống AIC nào có ablation cho từng thành phần.**

---

## 3. Mô hình và cơ chế khả thi trong ràng buộc của dự án

Ràng buộc: hai embedding toàn ảnh, GPU Colab/Kaggle miễn phí, CPU khi tìm kiếm, không caption/OCR/ASR.

| Cơ chế | Bằng chứng | Chi phí | Kết luận |
|---|---|---|---|
| **Chấm khoảnh khắc theo đường điểm của shot**: đề xuất theo shot, gộp shot liền kề vượt ngưỡng (Diwan et al., arXiv 2211.02178) | QVHighlights R1@0.5: cửa sổ trượt 29,7 → theo shot 40,2 → theo shot + gộp 48,3 | CPU | **Ưu tiên cao** |
| **Điểm tĩnh/động** (TFVTG, arXiv 2408.16219): trung bình trong trừ ngoài; tổng độ tăng sau làm mịn | Charades-STA mIoU 31,6 → 43,4 | CPU | **Ưu tiên cao** |
| **Gộp top-k trong khoảnh khắc** (X-Pool, arXiv 2203.15086) | CLIP zero-shot MSR-VTT R@1 31,5 → 33,6 (k = 3) | CPU | Dùng |
| **Rerank VLM hỏi có/không** (VQAScore, arXiv 2404.01291): P("Yes" \| ảnh, "Does this show {text}?") | Winoground group: CLIP-L 7,8; BLIP-2 ITM 17,5; LLaVA-1.5 29,8; CLIP-FlanT5-XXL 46,0. Nhưng trên INQUIRE, SigLIP SO400m làm reranker (AP 50,1) thắng LLaVA-1.6-7B (46,9) | Colab T4 **[ước tính]** | Tuỳ chọn; rà soát 2026-10-04 chọn Qwen3-VL-4B-Instruct (chính), Qwen3-VL-Reranker-8B, CLIP-FlanT5-XL (đối chứng); BLIP-2 ITM bị loại (chữ ≤ 32 token) |
| **Viết lại câu / nhiều cách diễn đạt** (CLIP prompt ensembling; VTG-GPT; GRAPE) | +3,5% ImageNet; +3,87 R1@0.5 (QVH); > 5 bản thì giảm do trôi nghĩa | một lần gọi LLM | Tuỳ chọn, phải ghi phiên bản |
| **Câu hỏi → mô tả cảnh có đáp án** (VideoAgent, arXiv 2403.10517) | chọn đoạn theo câu truy vấn hướng đoạn +3,6 độ chính xác (EgoSchema) | rule hoặc LLM | Dùng cho QA |
| **Crop / lưới 2×2** (SORCE, arXiv 2505.24441) | vật nhỏ R@5 36,7 → 47,9, nhưng **làm hại** truy vấn thường (Flickr R@5 95,5 → 84,8) nếu thay điểm toàn ảnh | encode thêm ~5× | Chỉ như điểm cộng có giới hạn, khi rerank |
| **QB-Norm chống hubness** (arXiv 2112.12777) | MSR-VTT R@1 45,6 → 47,2; bộ câu lệch miền làm hại (14,9 → 11,6) | tính trước một lần | Tuỳ chọn, cần bộ câu cùng miền |
| Late interaction (FILIP/ColPali) | cần train | ~445 GB lưu patch | **Loại** |
| Long-CLIP / FLAIR / LoTLIP | SigLIP thua trên câu dài (Urban-1k 62,1 vs FLAIR 87,7) | là encoder thứ ba | **Loại** khỏi phạm vi |
| ANN (HNSW, IVF-PQ) | không cần dưới vài triệu vector | | Giữ tìm kiếm chính xác FP16 |

Lưu ý về câu dài: Long-CLIP đo được độ dài *hiệu dụng* của CLIP chỉ ~20 token; SigLIP 2 train với 64
token. **Chưa có công trình nào đo** cách "tách câu, encode, gộp" với SigLIP/BEiT-3 đông lạnh: đó là
một thí nghiệm cần tự làm.

---

## 4. Nền tảng toán học: các kết quả dùng được

Kí hiệu: N ≈ 3,35·10⁵ keyframe; encoder e ∈ {SigLIP 2, BEiT-3} cho cosine s_e(q, x).

### 4.1 Nguyên lý xếp hạng theo xác suất (PRP, Robertson 1977)

Nếu tiện ích là tổng có trọng số giảm dần của các chỉ báo liên quan độc lập, xếp theo P(R = 1 | x, q)
giảm dần là tối ưu cho mọi k (bất đẳng thức sắp xếp lại). PRP **thất bại** khi các mục phụ thuộc nhau
(Chen & Karger, SIGIR 2006), ví dụ nhiều keyframe gần trùng của cùng một shot.

→ **Xếp hạng khoảnh khắc, không phải keyframe**: nếu mỗi mục trong danh sách là một giả thuyết riêng
(một khoảnh khắc), xác suất thành công @k = Σ_{i≤k} π(m_i) và PRP lại tối ưu.

### 4.2 Phân phối điểm và chuẩn hoá

- Cosine giữa vector ngẫu nhiên đều trên mặt cầu S^{d−1}: kỳ vọng 0, phương sai 1/d. Nhưng
  embedding thật **không đẳng hướng** (khoảng cách modality, Liang et al., NeurIPS 2022): điểm chữ–ảnh có
  độ lệch nền dương và thang riêng mỗi encoder; số hạng ⟨μ_T, x̃⟩ là **độ lệch riêng của từng ảnh,
  không phụ thuộc câu** (một cơ chế sinh hubness).
- **Giá trị cực trị:** max của n điểm nhiễu ~ Gumbel, vị trí ≈ μ₀ + σ₀√(2 ln n). Với n = 3,35·10⁵,
  √(2 ln n) ≈ 5,0: **keyframe không liên quan tốt nhất cao hơn nền ~5σ**. z = 4 ở hạng 1 là bằng chứng yếu.
- **Chuẩn hoá:** min–max neo vào điểm max (một biến Gumbel, chính nó mang tín hiệu); **z-score trên
  toàn kho neo vào nền**, và với N = 3,35·10⁵ thì trung bình/độ lệch gần như chính xác.
- Mô hình chuẩn–mũ (Manmatha et al., SIGIR 2001) cho xác suất hậu nghiệm từ phân phối điểm; bản cắt
  cụt (Arampatzis et al., SIGIR 2009) sửa lỗi không đơn điệu.

### 4.3 Lý thuyết gộp điểm

- **Bayes thơ:** nếu s_S ⫫ s_B | R thì logit P(R|s_S, s_B) = logit P(R|s_S) + logit P(R|s_B) − logit P(R).
  → cộng **log-odds đã hiệu chỉnh**, không cộng cosine.
- **Hai hệ tương quan** (mô hình Gauss cùng hiệp phương sai, z|R ~ N(μ_R, Σ), tương quan ρ, độ tách
  δ_e): thống kê tối ưu là tuyến tính w = Σ⁻¹δ. Cộng đều trọng số chỉ thắng hệ mạnh hơn khi
  δ_yếu > δ_mạnh·(√(2(1+ρ)) − 1); ví dụ ρ = 0,5 cần δ_yếu > 0,73·δ_mạnh. Hai hệ mạnh ngang nhau thì lợi
  √(2/(1+ρ)): √2 khi ρ = 0, chỉ 1,05 khi ρ = 0,8. → **Đo ρ và δ trước khi chọn trọng số**; một encoder
  yếu và tương quan cao có thể làm hại.
- CombMNZ ≡ 2·CombSUM khi chấm toàn kho (mọi mục đều có điểm từ cả hai hệ).
- **RRF** (Cormack et al., SIGIR 2009): bất biến với biến đổi đơn điệu, không cần hiệu chỉnh, nhưng bỏ
  mất thông tin "cách nền bao xa". Là baseline đối chứng, không phải đích đến.

### 4.4 Hubness

Radovanović et al. (JMLR 2010): khoảng cách tập trung khi số chiều lớn, các điểm gần trung tâm thành
"hub". Sửa: inverted softmax (trừ log-sum-exp trên bộ câu), CSLS (trừ ½ trung bình cosine với K câu
gần nhất), QB-Norm (chỉ sửa các ảnh là top-1 của bộ câu). Phần phạt không phụ thuộc câu nên tính trước
được; phải làm **trước khi gộp** vì hub khác nhau giữa hai encoder; bộ câu phải cùng miền và tách khỏi
câu đánh giá.

### 4.5 Mở rộng câu và relevance feedback

- Rocchio là nghiệm của max ⟨q, c_R − c_N⟩; trọng số feedback nên tăng theo số mẫu (đọc Bayes).
- Pseudo-relevance feedback trôi khi độ chính xác của top-m thấp; αQE (α = 3) giảm trôi bằng cách
  dồn trọng số vào láng giềng chắc chắn.
- **Khoảng cách modality:** cộng vector ảnh vào vector chữ trộn hai "nón", phần ảnh lấn át. → **Mở rộng
  trong không gian điểm** (z(⟨q,x⟩) + β·z(⟨c,x⟩), chuẩn hoá riêng từng số hạng), không trong không gian
  vector; chỉ bật khi dự đoán độ khó cho thấy câu dễ.

### 4.6 Câu nhiều phần có thứ tự

- V_j(t) = ℓ_j(t) + max_{t'<t}[V_{j−1}(t') − g(t−t')]; O(mn) với phạt tuyến tính (cực đại chạy) hoặc
  cửa sổ (deque đơn điệu).
- Đọc HMM: max-sum = Viterbi; thay max bằng log-sum-exp = thuật toán tiến (forward), cho xác suất "video
  chứa chuỗi này", bền hơn khi vị trí từng phần không chắc.
- **Chỉ được cộng log-likelihood ratio đã hiệu chỉnh**; cộng cosine thô ngầm giả định mọi phần có
  cùng một phép biến đổi affine từ cosine sang bằng chứng.
- **Thiên lệch độ dài:** dưới nhiễu, kỳ vọng tối ưu tăng như m·σ√(2 ln n) nên video dài thắng oan.
  Thống kê Karlin–Altschul (PNAS 1990) cho đuôi Gumbel có hiệu chỉnh độ dài; thực tế: dịch điểm để nền
  có kỳ vọng âm, rồi hiệu chỉnh theo nền hoán vị của từng video (**[áp dụng theo tương tự]**).

### 4.7 Gộp điểm theo thời gian

Với x_i = μ·r_i + ε_i, ε_i ~ N(0, σ²):
- mọi frame trong cửa sổ đều liên quan → **trung bình** là thống kê đủ (lọc khớp);
- đúng một frame chưa biết vị trí liên quan → log LR = **LSE_β(x)** − μ²/(2σ²), β = μ/σ²: SNR cao tiến về
  max, SNR thấp tiến về trung bình.
- **Không làm mịn qua ranh giới shot** (thêm frame có r_i = 0).
- Tổng láng giềng của paper A là trường hợp riêng (nhân hộp, không chuẩn hoá).

### 4.8 Đa dạng hoá

Xác suất thành công KIS f(S) = Σ_m π(m)·1[m được phủ] là hàm phủ có trọng số: đơn điệu, submodular.
Tham lam đạt ≥ (1 − 1/e)·OPT (Nemhauser et al., 1978), và **tối ưu chính xác** khi mỗi keyframe chỉ phủ
một khoảnh khắc. MMR chỉ là heuristic.

### 4.9 Dự đoán độ khó và hiệu chỉnh

Các đại lượng: trung bình z top-k (tương tự WIG), độ phân tán top-k (NQC), độ vượt của top-1 so với vị
trí Gumbel. Tương quan dự đoán độ khó trong IR chỉ ở mức vừa; với 60–90 câu, **chỉ fit 1–2 tham số**,
kiểm định chéo bỏ-một-câu. Platt/temperature scaling chỉ quan trọng khi so điểm giữa các hệ, các phần
hoặc các câu.

### 4.10 Đánh giá thống kê với ít câu

- R@K theo câu là Bernoulli → so cặp bằng **kiểm định McNemar** chính xác (chỉ đếm câu bất đồng; 9/10
  thuận lợi mới có p = 0,021).
- MRR/AIC: **kiểm định hoán vị dấu** + khoảng tin cậy bootstrap + cỡ hiệu ứng d_z (Smucker et al.,
  CIKM 2007; Sakai 2014).
- Cỡ mẫu: n ≈ 7,85/d_z² (α = 0,05, power 80%). Với 60 câu chỉ phát hiện được d_z ≥ 0,36; 91 câu,
  d_z ≥ 0,29.
- Nhiều phép so sánh: Holm. Câu chung video không độc lập: bootstrap theo cụm video. Chỉnh tham số
  trên chính tập test làm phồng mọi kiểm định.

---

## 5. Bản đồ liên kết: vấn đề → bằng chứng → nguyên lý

| Vấn đề trong hệ thống hiện có | Bằng chứng thực nghiệm | Nguyên lý toán | Hướng xử lý |
|---|---|---|---|
| Gộp hai model bằng chia max, trọng số cố định | Gộp AIC/VBS chưa ai so có kiểm soát; Memento +8 điểm (n = 24, lạc quan) | 4.2 (z toàn kho), 4.3 (log-odds, Σ⁻¹δ, điều kiện có lợi) | z toàn kho, đo ρ và δ, một trọng số chỉnh trên dev, RRF đối chứng |
| Frame gần trùng chiếm danh sách | VBS 2022: cụm ảnh giống nhau là bài học lớn | 4.1 (PRP thất bại), 4.8 (phủ submodular) | Xếp hạng khoảnh khắc, một đại diện mỗi khoảnh khắc |
| Ngữ cảnh láng giềng bằng tổng không chuẩn hoá | Diwan +18,6 R1@0.5 nhờ shot + gộp | 4.7 (trung bình vs LSE theo SNR, không qua shot) | Gộp trong shot bằng LSE/top-k, gộp shot liền kề |
| SuperGlobal với câu chữ | Gốc chỉ đo ảnh–ảnh | 4.5 (modality gap, trôi) | Bản đúng mã gốc + bản mở rộng trong không gian điểm, có cổng |
| Câu nhiều cảnh, giới hạn 64 token | Long-CLIP ~20 token hiệu dụng; VBS câu dài hơn tốt hơn | 4.6 (cộng LLR đã hiệu chỉnh, thiên lệch độ dài) | Tách phần, quy hoạch động theo giây, hiệu chỉnh độ dài |
| Ranh giới bằng ABTS | Lỗi logic (1.6); TFVTG +11,8 mIoU | 4.7 | Ranh giới theo shot + điểm tĩnh/động |
| Màu, số lượng, quan hệ | CLIP gần mức ngẫu nhiên trên SugarCrepe swap; VQAScore tốt hơn ~4× | | Rerank VLM có/không cho top ứng viên (tuỳ chọn) |
| Câu hỏi QA không mô tả cảnh | VideoAgent +3,6 | | Câu hỏi → mô tả cảnh có đáp án |
| Hub (phòng thu, MC, đồ hoạ) | QB-Norm +1,6 R@1; lệch miền làm hại | 4.4 | QB-Norm với bộ câu cùng miền (tuỳ chọn) |
| Không có số liệu | Cả hai paper, mọi hệ AIC | 4.10 | Bộ 91 câu có nhãn, dev/test, kiểm định cặp |

## 6. Khoảng trống chưa ai đo

1. **Đánh giá định lượng các thành phần của hai paper xuất phát**: chưa có công trình nào.
2. **So sánh có kiểm soát các cách gộp hai encoder** (cosine thô, chia max, z toàn kho, RRF, log-odds)
   trên dữ liệu kiểu AIC: chưa có.
3. **So sánh các công thức chấm truy vấn nhiều phần** (tích với max cửa sổ của SOMHunter, quy hoạch động
   của DANTE, beam của 2512.12935, RRF cửa sổ, tổng trước/sau của Vortex) trên cùng bộ câu: chưa có;
   đơn vị khoảng cách (chỉ số keyframe hay giây) chưa ai bàn.
4. **Tách câu dài + gộp điểm với SigLIP/BEiT-3 đông lạnh**: chưa có số đo.
5. **Mật độ keyframe và khử trùng lặp ảnh hưởng thế nào tới độ chính xác**: chưa có.
6. **Mức bổ sung thật giữa SigLIP 2 và BEiT-3** (ρ, δ, oracle): chưa có.

Các khoảng trống này nhỏ nhưng rõ ràng, đo được trong phạm vi đồ án, và mỗi cái gắn với một thành
phần cụ thể của hai paper được kế thừa.

## 7. Bài học tự rút ra từ CEA

CEA (đã thử cài rồi gỡ, 2026-10-04) có hai ý đúng mà nghiên cứu xác nhận: chuẩn hoá theo toàn kho (4.2) và cộng
bằng chứng đã hiệu chỉnh dọc theo thời gian (4.6). Nhưng nó có bốn chỗ chưa vững:

1. **Trọng số thích nghi theo câu** không có cơ sở đủ mạnh: lý thuyết (4.3) cho thấy trọng số tối ưu
   phụ thuộc δ và ρ thật, còn dự đoán độ khó chỉ tương quan vừa (4.9). Nên bắt đầu bằng một trọng số
   toàn cục chỉnh trên dev.
2. **Không hiệu chỉnh độ dài video** trong quy hoạch động (4.6).
3. **Xếp hạng keyframe** thay vì khoảnh khắc (4.1, 4.8).
4. **Điểm sàn `skip = 3`** chọn bằng lập luận cho một encoder; đo trên kho thật cho thấy nhiễu sau
   gộp có độ lệch chuẩn ~0,7 nên sàn này nghiêm hơn dự kiến, còn mức nhiễu cao nhất toàn kho ~5σ (4.2)
   cho thấy cần phân biệt nhiễu trong một video với nhiễu toàn kho.

Kiến trúc mới giữ phần đúng, sửa bốn chỗ trên, và quan trọng hơn: **đi lên từ bộ khung của hai
paper**, mỗi bước thay một heuristic bằng một cơ chế có cơ sở và đo được.
