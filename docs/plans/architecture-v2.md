# Kế hoạch kiến trúc v2: kế thừa hai paper, thay heuristic bằng cơ chế có cơ sở

> Trạng thái: **đã duyệt** (2026-10-04). Giai đoạn 1 (nền đối chứng): **đã cài đặt** (2026-10-05),
> chờ nhãn dev và server encoder để chạy trên dữ liệu thật. Các giai đoạn sau chưa bắt đầu.
> Cơ sở: `docs/research/foundations.md` (đọc kèm; các số 4.x dưới đây trỏ tới mục toán ở đó).

> **Ghi chú triển khai (2026-11-21), cho phạm vi đồ án.** Mục tiêu hiện tại là xây hệ thống chạy được,
> không đánh giá: xem [system-build-plan.md](system-build-plan.md) và [../demo.md](../demo.md). Mã
> khác kế hoạch dưới đây ở các điểm sau (kế hoạch giữ nguyên làm tài liệu thiết kế):
>
> - Khối [2]: điểm shot hiện là **max** các keyframe trong shot (`pipeline.shot_scores`), chưa phải
>   LSE_β hay trung bình top-k. Số hạng tương phản (λ_c, điểm tĩnh TFVTG) **đã cài**
>   (`V2Config.contrast`, `contrast_shots`), chỉ bật ở `v2-full` / `v2-forward`.
> - Khối [3]: cửa sổ W_max **đã cài** (`V2Config.window`, tính bằng giây giữa hai phần liên tiếp;
>   `alignment.window_bounds` + cực đại trượt chính xác) và biến thể "tiến" (`alignment.forward_scores`,
>   `V2Config.forward`), cả hai đối chiếu với bản vét cạn trong test. Biến thể tiến cộng log-sum-exp trên
>   mọi đường đi nên thiên về video có nhiều đường trung bình; dùng để so, không dùng làm mặc định.
> - Khối [6]: tinh chỉnh ranh giới trong shot đầu/cuối **đã cài** (`V2Config.refine`): đầu dịch tới
>   keyframe của shot đầu nơi bằng chứng tăng mạnh nhất, cuối tới keyframe của shot cuối nơi giảm mạnh
>   nhất, không vượt qua keyframe đại diện. Chưa làm làm mịn chuỗi điểm kiểu TFVTG.
> - Khối [1]: sau khi gộp `w·z_S + (1−w)·z_B`, `pipeline._fuse` chuẩn hoá z **thêm một lần** trên toàn
>   kho, để mọi ngưỡng ở các khối sau tính theo độ lệch chuẩn của nhiễu.
> - Khối [5]: chỉ có PRF trong không gian điểm (`MomentSearcher.feedback`); rerank VLM (Qwen3-VL) và
>   đối chứng CLIP-FlanT5 **không làm** trong đồ án: VLM đọc pixel nên vượt phạm vi "chỉ hai image
>   embedding" của `AGENTS.md`.
> - Khối [7]: đã có tìm ảnh-sang-ảnh (`MomentSearcher.search_frame`, `/api/similar`), chọn frame mốc
>   (`search_anchored`, `/api/anchor`: căn các phần chỉ trong video đó, phần khớp mốc nhất được ghim vào
>   shot mốc) và feedback Bayes kiểu SOMHunter (`feedback.py`, `search_feedback`, `/api/feedback`;
>   chỉ chấm lại `feedback_pool` = 5.000 keyframe tốt nhất, trạng thái là danh sách các vòng do client
>   giữ). Chưa làm: người dùng mô phỏng để đánh giá feedback (ngoài phạm vi đồ án).
> - Chưa làm ở khối [2] và [4]: điểm shot dạng LSE_β và giới hạn mềm số khoảnh khắc mỗi video.
> - Trừ hub (QB-Norm) có trong mã nhưng không bật ở giao diện demo.
> - Hai phương pháp mới `v2-full` (= `v2-parts` + tương phản + cửa sổ 300 s + tinh chỉnh ranh giới) và
>   `v2-forward` (= `v2-full` xếp video theo điểm tiến). Giá trị mặc định λ_c = 0,5 và W_max = 300 s
>   được chọn theo lập luận (300 s là khoảng cách tối đa giữa hai phần mà MERVIN còn chấp nhận), **chưa
>   chỉnh trên dữ liệu**. Demo mặc định là `v2-full` (theo yêu cầu của người dùng, 2026-11-21), dù chưa
>   đo so với `v2-parts`; `v2-full-prf` là `v2-full` có PRF (ô PRF của giao diện chọn giữa hai bản).

## 0. Mục tiêu và nguyên tắc

**Mục tiêu.** Một hệ thống tìm khoảnh khắc chỉ dùng hai embedding ảnh (SigLIP 2, BEiT-3), **giữ đúng
bộ khung của hai paper xuất phát** (2504.08384, 2504.09298), nhưng mỗi khối được thay bằng một cơ chế:
(a) có cơ sở toán học, (b) có bằng chứng từ công trình khác, (c) **đo được** trên dữ liệu của dự án.

**Ba nguyên tắc làm việc**

1. **Kế thừa trung thực trước, cải tiến sau.** Mỗi khối của hai paper được dựng lại đúng như mô tả
   (chỗ paper không nói thì chọn và ghi lại), đo trước. Bản cải tiến được so với chính bản đó.
2. **Mỗi thay đổi một dòng ablation.** Thêm từng thay đổi một, đo trên `dev`, giữ lại chỉ khi có lợi
   hoặc không hại; `test` chỉ chạy một lần ở cuối.
3. **Không thêm thành phần không có lý do.** Thành phần nào không qua được cổng đo thì bỏ, kể cả nếu
   nó hay về lý thuyết.

## 1. Kiến trúc tổng thể

```
                          ┌──────────── OFFLINE (đã có) ────────────┐
                          │ TransNetV2 → keyframe theo shot (khử trùng│
                          │ lặp pHash+cosine) → SigLIP 2 + BEiT-3    │
                          │ → index FP16, metadata shot/thời gian    │
                          └──────────────────────────────────────────┘
câu truy vấn (EN, bản v3; đánh giá trên 86 câu KIS + QA)
   │
[0] HIỂU CÂU ── task; QA: câu hỏi → mô tả cảnh; câu đầy đủ q₀ + các phần có thứ tự q₁..q_m
   │
[1] BẰNG CHỨNG ĐÃ HIỆU CHỈNH ── kế thừa ensemble (paper A)
   │   z-score toàn kho mỗi encoder → (tuỳ chọn) trừ hub → gộp w·z_S + (1−w)·z_B
   │
[2] BẰNG CHỨNG THEO SHOT & ĐỀ XUẤT KHOẢNH KHẮC ── kế thừa rerank láng giềng (paper A)
   │   gộp keyframe trong shot (LSE/top-k) → gộp các shot liền kề vượt ngưỡng → khoảnh khắc
   │
[3] CĂN CHỈNH NHIỀU PHẦN ── kế thừa tìm đầu/cuối (paper A) và ABTS (paper B), DANTE
   │   quy hoạch động trên shot, khoảng cách theo giây, hiệu chỉnh độ dài video
   │
[4] XẾP HẠNG KHOẢNH KHẮC ── mới (PRP trên khoảnh khắc)
   │   một đại diện mỗi khoảnh khắc, phủ tham lam, top-100
   │
[5] RERANK ── kế thừa SuperGlobal (paper B)
   │   PRF trong không gian điểm, có cổng; VLM Qwen3-VL-4B hỏi có/không (Colab/Kaggle)
   │
[6] RANH GIỚI ── kế thừa tìm đầu/cuối và ABTS
   │   ranh giới theo shot, tinh chỉnh bằng đường điểm
   ▼
top-100 khoảnh khắc (+ ranh giới) ──► UI tương tác (kế thừa): chọn mốc, tìm ảnh-sang-ảnh, feedback
```

## 2. Đặc tả từng khối

Mỗi khối ghi: kế thừa từ đâu → vấn đề → cơ chế mới → cơ sở → tham số và cách chọn → ablation.

### [0] Hiểu câu

- **Kế thừa:** paper A, B để người dùng tự tách câu đầu/cuối; TFVTG, VideoAgent tách tự động.
- **Vấn đề:** câu dài nhiều cảnh (64 token, độ dài hiệu dụng ~20 token); câu hỏi QA không mô tả cảnh.
- **Cơ chế (quyết định 2026-10-04: dùng LLM làm cách chính):** một LLM đọc câu tiếng Anh và trả về
  một **câu truy vấn có cấu trúc** (JSON, kiểm tra bằng schema):
  - `whole` (q₀): cả câu viết gọn kiểu caption, ≤ 64 token, giữ mọi chi tiết nhìn thấy được. Luôn có,
    vì tách câu làm mất ràng buộc giữa các câu;
  - `parts` (q₁..q_m): các cảnh theo thứ tự thời gian, mỗi phần là **một câu đủ nghĩa** (thay đại từ
    như "the same step" bằng nội dung cụ thể), ≤ 64 token;
  - QA: `scene` = mô tả cảnh mà đáp án nằm trong đó (câu khẳng định, không phải câu hỏi), `question`
    giữ nguyên để báo cáo;
- **Quy tắc cho LLM** (giống quy tắc dịch v3): không thêm, không suy đoán chi tiết; giữ nguyên độ mơ hồ;
  không dựa vào video hay nhãn (LLM chỉ thấy câu chữ, nên không có rò rỉ đáp án).
- **Nguồn LLM:**
  - Bộ 86 câu đánh giá (KIS + QA): sinh **một lần**, lưu thành file cache (`artifacts/eval/`, không commit vì
    chứa nội dung đề), kèm tên model, phiên bản, prompt, nhiệt độ 0, ngày sinh và hash. Mọi lần chạy
    đánh giá đọc file này, nên kết quả tái lập được dù model API đổi về sau.
  - Câu mới trên UI: gọi Gemini API (khoá đặt trong biến môi trường, không commit) qua cùng prompt, có
    cache; không có khoá thì dùng bộ tách bằng luật.
  - Đề xuất dùng **Gemini với phiên bản cố định** (ID ổn định, ví dụ `gemini-3.5-flash`) cho cả hai
    trường hợp, để một quy trình duy nhất áp dụng được cho câu mới. Lưu ý: Gemini 3.x được khuyên
    giữ nhiệt độ 1,0 nên kết quả không xác định; vì vậy sinh **một lần rồi cache**, ghi ngày và mức
    "thinking". Gói miễn phí được Google dùng dữ liệu gửi lên: kiểm tra điều khoản dữ liệu AIC trước
    khi gửi nội dung đề, hoặc dùng gói trả phí. Claude (mình) viết và rà prompt, kiểm tra từng kết quả của 86 câu; có thể
    sinh thêm một bản bằng Claude để so hai LLM.
- **Bộ tách bằng luật** (`split_events`, đã có) giữ làm đối chứng và phương án dự phòng.
- **Cơ sở:** VideoAgent (+3,6 nhờ truy vấn hướng đoạn); GenSearch, RAPID (viết lại bằng LLM có lợi trên
  VBS/AIC); GRAPE (viết lại dài dòng hoặc dịch máy móc làm hại).
- **Ablation:** chỉ q₀ / chỉ các phần / q₀ + các phần; LLM vs luật; (tuỳ chọn) thêm 3–5 cách diễn đạt
  rồi lấy trung bình vector (CLIP prompt ensembling +3,5%; VTG-GPT: quá 5 bản thì giảm).

### [1] Bằng chứng đã hiệu chỉnh (thay ensemble chia-max của paper A)

- **Vấn đề:** chia max không khử độ lệch nền và độ phân tán; điểm 0 cho frame ngoài top-50; trọng số
  cố định không lý do.
- **Cơ chế:**
  1. Chấm toàn kho cả hai encoder (đã có, ~0,1 s/encoder).
  2. z_e(u, x) = (s − trung bình) / độ lệch chuẩn trên toàn kho. So hai cách ước lượng: mean/sd (chính
     xác ở N = 3,35·10⁵) và median/MAD (bền với đuôi).
  3. (Tuỳ chọn) Trừ hub theo QB-Norm với bộ câu cùng miền, tách khỏi câu đánh giá (đã có bộ câu chung
     và script tính).
  4. Gộp E = w·z_S + (1 − w)·z_B với **một w toàn cục** chỉnh trên dev.
- **Cơ sở:** 4.2 (z neo vào nền, max nhiễu ~5σ), 4.3 (log-odds; điều kiện gộp có lợi; Σ⁻¹δ).
- **Phân tích bắt buộc trước khi chốt w:** đo tương quan ρ giữa z_S và z_B, độ tách δ_e của từng encoder
  trên câu có nhãn, và oracle (chọn encoder tốt hơn cho từng câu). Nếu điều kiện trong 4.3 không thỏa
  thì báo cáo và dùng encoder mạnh hơn.
- **Ablation:** cosine thô cộng; chia max top-50 (paper A, đúng mô tả); RRF k = 60; z cộng đều; z với
  w chỉnh; có/không trừ hub.

### [2] Bằng chứng theo shot và đề xuất khoảnh khắc (thay tổng láng giềng của paper A)

- **Vấn đề:** tổng láng giềng không chuẩn hoá, thiệt ở mép, có thể cộng qua ranh giới shot; xếp hạng
  từng keyframe gần trùng.
- **Cơ chế:**
  1. Điểm shot = LSE_β trên các keyframe của shot (trung bình ~2,7 keyframe/shot). β chọn theo SNR (4.7),
     so với max và trung bình top-k.
  2. Khoảnh khắc ứng viên = mỗi shot, cộng các dãy shot liền kề cùng video có điểm vượt ngưỡng θ
     (gộp kiểu watershed).
  3. Điểm khoảnh khắc (câu một phần) = điểm shot tốt nhất + λ_c·(trung bình trong − trung bình lân cận
     ngoài) (điểm tĩnh của TFVTG).
- **Cơ sở:** 4.7 (gộp tối ưu theo mô hình tín hiệu, không qua shot); Diwan (shot + gộp: R1@0.5
  29,7 → 48,3); TFVTG (mIoU 31,6 → 43,4); X-Pool (top-k +2,1).
- **Tham số:** β (hoặc k), θ, λ_c: chỉnh trên dev, tối đa 2 tham số mỗi lần.
- **Ablation:** tổng láng giềng của paper A (đúng mô tả, cửa sổ ±1/±2/±3 keyframe); max; trung bình;
  LSE; có/không gộp shot; có/không số hạng tương phản.

### [3] Căn chỉnh nhiều phần (tổng quát hoá tìm đầu/cuối của paper A, ABTS của paper B, DANTE)

- **Vấn đề:** paper A, B cần người chọn frame mốc và chỉ có 2 phần; DANTE phạt theo chỉ số keyframe,
  dùng cosine thô, không hiệu chỉnh độ dài; ABTS có lỗi logic (foundations 1.6).
- **Cơ chế:**
  1. ℓ_j(s) = bằng chứng đã hiệu chỉnh của phần j tại shot s, **trừ đi mức nhiễu cao nhất kỳ vọng
     trong video đó**: τ(n) ≈ σ₀·√(2 ln n), với n là số shot của video và σ₀ là độ lệch chuẩn nền sau
     gộp (đo được, ~0,7). Nhờ vậy nền có kỳ vọng âm và video dài không thắng oan.
  2. Quy hoạch động trên shot theo thứ tự thời gian, phạt khoảng cách theo **giây**, giới hạn cửa sổ
     W_max; phần không có bằng chứng được bỏ qua (điểm 0 sau khi trừ τ). Code quy hoạch động hiện có
     (`alignment.py`, đã đối chiếu vét cạn) được dùng lại, đổi đơn vị sang shot và thêm cửa sổ.
  3. Điểm khoảnh khắc nhiều phần = điểm đường đi + bằng chứng của câu đầy đủ q₀ trong khoảnh khắc.
  4. Biến thể "tiến" (log-sum-exp thay max) để so.
- **Cơ sở:** 4.6 (cộng LLR đã hiệu chỉnh; Viterbi/forward; Karlin–Altschul cho độ dài); SOMHunter,
  vitrivr, VISIONE (cửa sổ thời gian); DANTE.
- **Ablation:** chỉ q₀ (không căn chỉnh); công thức SOMHunter (tích + max cửa sổ); DANTE đúng mô tả
  (cosine thô, chỉ số keyframe); bản mới không hiệu chỉnh độ dài; bản mới đầy đủ.

### [4] Xếp hạng khoảnh khắc và tạo danh sách (mới)

- **Vấn đề:** xếp keyframe vi phạm giả định của PRP; nhiều keyframe của cùng một khoảnh khắc chiếm chỗ.
- **Cơ chế:** sắp khoảnh khắc theo điểm; mỗi khoảnh khắc trả **một** keyframe đại diện (keyframe có bằng
  chứng q₀ cao nhất trong khoảnh khắc); bỏ khoảnh khắc chồng lấn với khoảnh khắc đã chọn (phủ tham
  lam); giới hạn mềm số khoảnh khắc mỗi video chỉ khi cần.
- **Cơ sở:** 4.1, 4.8 (tham lam tối ưu chính xác khi phủ rời nhau).
- **Ablation:** danh sách keyframe gộp theo shot (như hiện nay) vs danh sách khoảnh khắc.

### [5] Rerank (thay SuperGlobal của paper B)

- **Vấn đề:** SuperGlobal được thiết kế cho ảnh–ảnh; khi truy vấn là chữ, S2 lấn át và trôi (1.5).
- **Cơ chế:**
  1. Dựng **hai bản đối chứng trung thực**: đúng paper GRAB, và đúng mã chính thức (M = 400, K = 9,
     β = 0,15). Bản hiện có trong repo được sửa.
  2. **PRF trong không gian điểm:** lấy top-r khoảnh khắc chắc chắn nhất; với mỗi ứng viên, z của độ
     tương đồng ảnh–ảnh tới tâm (có trọng số kiểu αQE) của nhóm đó, loại các keyframe cùng shot/cận kề;
     E' = E + β·z_prf. **Chỉ bật khi dự đoán độ khó cho thấy top chắc chắn** (độ vượt của top-1 so với vị
     trí Gumbel).
  3. (Giai đoạn 4, đã quyết dùng Qwen3-VL-4B-Instruct) **Rerank bằng VLM** cho top-50 (mở rộng 100 nếu Recall@100 hơn hẳn
     Recall@50), chạy offline trên Colab/Kaggle, kết quả lưu cache để đánh giá tái lập. Chọn mô hình
     theo rà soát 2026-10-04:
     - **Chính: `Qwen/Qwen3-VL-4B-Instruct`** (Apache-2.0, ~9 GB fp16, vừa một T4) dùng làm bộ chấm
       có/không kiểu VQAScore: điểm = logit("Yes") − logit("No") ở token đầu. Chạy fp16 + sdpa (T4
       không có bf16/FlashAttention-2); kiểm tra inf/NaN từng lô, tính lại bằng fp32 khi cần. Ước tính
       ~20–40 phút cho 9.000 cặp **[chưa đo]**.
     - **Reranker chuyên dụng: `Qwen/Qwen3-VL-Reranker-8B`** (Apache-2.0, train cả trên ảnh tự nhiên
       và khoảnh khắc video) trên Kaggle 2×T4. Bản 2B không hơn bộ embedding ở mảng ảnh nên bỏ. Đã
       biết yếu với phủ định.
     - **Đối chứng kinh điển: CLIP-FlanT5-XL** (mô hình VQAScore gốc; Winoground group 46,0).
     - **Loại:** BLIP-2 ITM (chữ tối đa 32 token, câu của ta 49–90 từ); Gemma 3 (tràn số fp16 trên
       T4); jina-reranker-m0 (thiên về tài liệu, giấy phép phi thương mại).
     - **Gemini** chỉ làm **mức trần tham chiếu** trên một tập con, không làm reranker báo cáo chính:
       bản 3.x không trả logprob (chỉ chấm điểm bằng lời, thô), Google khuyên giữ nhiệt độ 1,0 (khó tái
       lập), và gói miễn phí được dùng dữ liệu gửi lên.
     - **Gộp điểm:** chuẩn hoá z trong top-K cho cả điểm tầng một và log-odds của VLM, rồi
       final = α·z_VLM + (1 − α)·z_tầng-một, α chọn bằng kiểm định chéo; báo cả RRF và rerank thuần.
       **Không giả định VLM nhỏ sẽ thắng:** trên INQUIRE (arXiv 2411.02537), SigLIP SO400m dùng làm
       reranker (AP 50,1) thắng LLaVA-1.6-7B (46,9) và BLIP-2 (40,0); tầng một của ta chính là SigLIP 2
       SO400m.
     - **Câu nhiều cảnh:** so (a) cả câu với nhiều frame của khoảnh khắc và (b) chấm từng phần q_j,
       lấy max trên các frame, giữ ràng buộc thứ tự, rồi gộp.
     - **Phân tích lỗi theo nhóm:** đếm, màu/gắn thuộc tính, quan hệ không gian, chữ trên màn hình,
       phủ định.
     Cần notebook mới theo quy tắc của `AGENTS.md`.- **Cơ sở:** 4.5 (trôi, khoảng cách modality, mở rộng trong không gian điểm); αQE; VQAScore; Qwen3-VL-Reranker
  (arXiv 2601.04720); INQUIRE (arXiv 2411.02537).
- **Ablation:** không rerank; SuperGlobal (2 bản); PRF có/không cổng; VLM.

### [6] Ranh giới (thay ABTS)

- **Cơ chế:** ranh giới = điểm cắt TransNetV2 của shot đầu và cuối trong khoảnh khắc; nếu câu có phần
  đầu/cuối thì dùng các shot được gán cho phần đó; tinh chỉnh trong shot theo độ tăng/giảm của đường
  điểm (điểm động TFVTG).
- **Đánh giá:** sai số ranh giới (giây) trên các câu có nhãn đoạn đầy đủ. KIS chỉ chấm frame trong
  đoạn nên khối này chủ yếu phục vụ QA và UI.
- **Ablation:** ABTS đúng mô tả (một cửa sổ 20 s, tương đương) vs ranh giới theo shot.

### [7] Lớp tương tác (kế thừa giao diện của hai paper; đã quyết: bắt buộc)

- Danh sách theo khoảnh khắc/video; chọn frame mốc thì chạy [3] giới hạn trong video đó (đúng tinh thần
  tìm đầu/cuối của paper A, B).
- **Tìm ảnh-sang-ảnh** từ một keyframe đã chọn (VBS: tốt nhất trên bài khó).
- **Feedback Bayes kiểu SOMHunter** (nhân dồn theo ảnh thích/không thích), đánh giá bằng người dùng mô
  phỏng lấy encoder còn lại làm oracle (tránh tự khen chính mình).

## 3. Đánh giá

> **Quyết định 2026-10-05:** không gán nhãn thêm. Đánh giá chính bằng **so sánh mù A/B**: với mỗi câu,
> UI đặt kết quả của hai phương pháp cạnh nhau, xáo ngẫu nhiên trái/phải và giấu tên; người xem bấm
> "trái tốt hơn", "phải tốt hơn" hoặc "ngang nhau". Mỗi cặp phương pháp được đếm thắng/thua/hoà và
> kiểm định dấu chính xác (bỏ các câu hoà), hiệu chỉnh Holm khi so nhiều cặp
> (`scripts/analyze_votes.py`). Một lần so 27 câu dev mất ~15 phút. Cách này cho biết bên nào tốt
> hơn, không cho R@k/MRR chính xác; tham số dùng giá trị mặc định có lập luận thay vì chỉnh trên
> nhãn. 16 câu đã gán nhãn vẫn được chấm R@k/MRR làm kiểm tra phụ. Các mục dưới đây (thước đo theo
> nhãn) áp dụng cho phần câu có nhãn.

- **Bộ câu (phạm vi KIS + QA, quyết định 2026-10-04):** 86 câu bản dịch v3 (65 KIS, 21 QA; dev 20 + 7,
  test 45 + 14). 5 câu TRAKE nằm ngoài phạm vi, vẫn có trong file v3 nhưng không được gán nhãn.
- **Thẻ phân tích:** kết luận sàng lọc cũ (`core`, `hard`, `exclude` và lý do như `read_text`) giữ làm
  thẻ để phân tích "giới hạn của visual-only", không dùng để lọc câu.
- **Thước đo:** điểm kiểu AIC (trung bình R@{1, 5, 20, 50, 100}), R@1/5/20/100, MRR; thêm R@k ở mức video;
  sai số ranh giới cho QA.
- **Kiểm định:** McNemar cho R@k; hoán vị dấu + bootstrap theo cụm video cho MRR/AIC; Holm cho nhiều so
  sánh; báo cỡ hiệu ứng d_z. Với 59 câu test KIS + QA, chỉ phát hiện được d_z ≥ ~0,36: kết luận phải viết thận
  trọng tương ứng.
- **Chống thiên lệch nhãn:** khi gán nhãn, tìm bằng nhiều phương pháp (các fusion, sau này v2);
  báo số câu "không tìm thấy" cùng kết quả.
- **Tái lập:** mọi lần chạy ghi cấu hình, phiên bản câu, hash file câu/vector, revision index/encoder (đã
  có trong harness).

## 4. Lộ trình triển khai (sau khi duyệt)

| Giai đoạn | Nội dung | Cổng đi tiếp |
|---|---|---|
| **1. Nền đối chứng** | Chuyển harness sang 86 câu v3 (KIS + QA); sửa SuperGlobal thành hai bản trung thực; tổng láng giềng các cửa sổ; mô phỏng tìm đầu/cuối của paper A và ABTS (frame mốc = top-1, và mốc oracle); thêm R@k mức video, phân tích theo thẻ, kiểm định cặp; script phân tích ρ, δ, oracle | Đủ nhãn dev (≥ 25 câu KIS+QA) |
| **2. Khối [1] + [4]** | Chế độ so sánh mù A/B trên UI + `analyze_votes.py`; z toàn kho (mean/sd), w = 0,5 mặc định (hoặc theo `analyze_encoders` trên các câu có nhãn), hub tuỳ chọn; danh sách theo khoảnh khắc | [1] không thua RRF/chia max trong so sánh mù |
| **3. Khối [2] + [3] + [0]** | Gộp trong shot, đề xuất khoảnh khắc, căn chỉnh nhiều phần có hiệu chỉnh độ dài, q₀ + các phần | Có lợi trên câu nhiều cảnh, không hại câu một cảnh |
| **4. Khối [5] + [6]** | PRF trong không gian điểm có cổng; ranh giới theo shot; notebook rerank Qwen3-VL-4B-Instruct (chạy offline cho top-50 của mỗi câu, lưu cache điểm); gộp với tầng một | Giữ từng khối chỉ khi có lợi trên dev |
| **5. Chốt và đo test** | Đóng băng cấu hình, chạy test một lần, viết kết quả + phân tích lỗi | |
| **6. Tương tác** | UI theo khoảnh khắc; chọn mốc chạy căn chỉnh trong video; ảnh-sang-ảnh; feedback Bayes; người dùng mô phỏng để đánh giá | Feedback chỉ giữ nếu thắng trong mô phỏng |

Trạng thái (2026-10-05): mã của giai đoạn 1–3 đã có, kèm PRF của giai đoạn 4 và tách câu bằng
Gemini; chưa có phiếu so sánh mù hay số liệu trên dữ liệu thật, nên chưa cổng nào được xác nhận.
Còn lại: notebook rerank VLM (giai đoạn 4), chốt và đo (5), tương tác (6).

Mỗi giai đoạn kết thúc bằng: test xanh, kiểm tra của `AGENTS.md`, một bảng kết quả dev, và một commit
riêng (khi bạn đồng ý commit).

## 5. Tái sử dụng mã hiện có

| Có sẵn | Dùng cho |
|---|---|
| `system.DenseScorer`, `search.RetrievalIndex` | Chấm toàn kho, metadata shot/thời gian |
| `baselines.py` (7 baseline) | Nền đối chứng; sửa SuperGlobal |
| `calibration.robust_z`, `load_hub_stats` + `scripts/build_hub_stats.py` | Khối [1] |
| `alignment.align` (đã đối chiếu vét cạn) | Khối [3], đổi sang shot + cửa sổ + hiệu chỉnh độ dài |
| `query_structure` (`parse_query`, `split_events`) | Khối [0] |
| `evaluation.py`, `query_vectors.py`, `scripts/evaluate_retrieval.py`, `labels_to_queries.py` | Đánh giá |
| UI (`serve_ui.py`, `ui.html`) | Gán nhãn, sau này lớp tương tác |
| (CEA) | Đã gỡ 2026-10-04; ý tưởng đúng được giữ trong các khối [1] và [3] |

## 6. Đóng góp kỳ vọng (phát biểu trung thực)

1. **Đánh giá định lượng đầu tiên, tái lập được** của các thành phần trong hai paper xuất phát, trên
   dữ liệu AIC, kèm dựng lại trung thực (gồm chỗ mã SuperGlobal khác paper).
2. **Một phiên bản có cơ sở của từng thành phần**, mỗi thay đổi suy ra từ lý thuyết truy hồi/xác suất
   (z neo nền, gộp log-odds, xếp hạng khoảnh khắc theo PRP, gộp theo SNR, căn chỉnh có hiệu chỉnh độ
   dài, PRF trong không gian điểm) và được kiểm chứng bằng ablation.
3. **Phân tích mức bổ sung giữa SigLIP 2 và BEiT-3** (ρ, δ, oracle) và giới hạn của visual-only theo
   loại câu.

Nếu một cải tiến không có lợi, đó vẫn là kết quả có giá trị (và phải báo).

## 7. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Ít nhãn, kiểm định yếu | So sánh mù A/B + kiểm định dấu; không tuyên bố quá mức |
| Chỉnh quá nhiều tham số trên dev nhỏ | ≤ 2 tham số mỗi khối, kiểm định chéo bỏ-một-câu |
| Thiên lệch khi gán nhãn | Tìm bằng nhiều phương pháp; báo số câu không tìm thấy |
| VLM chậm hoặc lỗi fp16 trên T4 | Chạy offline có cache; kiểm tra inf/NaN, tính lại bằng fp32; hệ thống lõi vẫn chạy trên CPU |
| Hết thời gian | Thứ tự cắt: [7] → VLM → hub → biến thể "tiến" |

## 8. Các quyết định đã chốt (2026-10-04)

1. **Phạm vi:** KIS và QA. Không làm TRAKE.
2. **Tách và viết lại câu:** LLM là cách chính, dùng **Gemini** phiên bản cố định; sinh một lần và lưu
   cache cho bộ đánh giá; bộ tách bằng luật làm đối chứng và dự phòng.
3. **Rerank:** **Qwen3-VL-4B-Instruct** làm bộ chấm có/không (khối [5]).
4. **Lớp tương tác:** bắt buộc (giai đoạn 6).
5. **CEA:** đã gỡ.

**Câu hỏi còn mở:** xem mục 9.

## 9. Câu hỏi còn mở

- **Cách dùng Qwen3-VL-4B:** điểm có/không phụ thuộc câu truy vấn, nên không tính trước cho từng
  keyframe một lần là xong được. Kế hoạch: với bộ đánh giá, chạy offline cho top-50 của mỗi câu và lưu
  cache; với UI, thêm một server trên Colab (cạnh server encoder) để rerank câu mới. Nếu ý bạn là
  **sinh caption cho cả 335k keyframe** bằng Qwen3-VL thì đó là việc khác: tốn khoảng ~90 giờ T4
  **[ước tính]** và đưa caption trở lại hệ thống, trái phạm vi visual-only hiện tại.
