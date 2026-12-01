<div align="center">

# Kairos

### Truy hồi khoảnh khắc video dựa trên mô tả ngôn ngữ tự nhiên

**Đồ án cơ sở trong Khoa học dữ liệu · Khoa Khoa học Ứng dụng · Trường Đại học Bách khoa, ĐHQG-HCM · Học kỳ 261**

![Python](https://img.shields.io/badge/Python-3.12-0B5CAD?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/quản_lý_gói-uv-0B5CAD)
![Tests](https://img.shields.io/badge/pytest-406_đạt-138A6A)
![E2E](https://img.shields.io/badge/kiểm_thử_đầu_cuối-33%2F33-138A6A)
![Ruff](https://img.shields.io/badge/Ruff-sạch-138A6A)
![Encoders](https://img.shields.io/badge/SigLIP_2_%2B_BEiT--3-đặc_trưng_ảnh-C9790C)

</div>

Kairos nhận một câu mô tả tiếng Anh, hoặc một ảnh, rồi trả về danh sách **khoảnh khắc**:
video nào, từ giây nào đến giây nào, kèm khung hình minh họa. Hệ thống tìm trên toàn bộ kho
**AIC 2026** gồm 873 video (khoảng 130,6 giờ), chỉ dựa trên đặc trưng ảnh của hai mô hình thị
giác và ngôn ngữ **SigLIP 2** và **BEiT-3** trích từ 335 477 khung hình đại diện. Sau mỗi lượt
tìm, người dùng có thể kiểm tra và tinh chỉnh kết quả qua nhiều lượt.

<p align="center">
  <img src="docs/assets/pipeline-overview.png" width="760" alt="Hai giai đoạn của phương pháp: chuẩn bị dữ liệu một lần và truy hồi cho mỗi yêu cầu">
  <br><sub><b>Hình 1.</b> Hai giai đoạn của phương pháp: chuẩn bị dữ liệu một lần cho toàn kho và truy hồi cho mỗi yêu cầu.</sub>
</p>

## Mục lục

1. [Điểm nổi bật](#điểm-nổi-bật)
2. [Bài toán và phạm vi](#bài-toán-và-phạm-vi)
3. [Phương pháp](#phương-pháp)
4. [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
5. [Kết quả kiểm thử và hiệu năng](#kết-quả-kiểm-thử-và-hiệu-năng)
6. [Cài đặt và vận hành](#cài-đặt-và-vận-hành)
7. [Cấu trúc kho mã](#cấu-trúc-kho-mã)
8. [Báo cáo đồ án](#báo-cáo-đồ-án)
9. [Hạn chế và hướng phát triển](#hạn-chế-và-hướng-phát-triển)
10. [Trích dẫn và tài liệu tham khảo](#trích-dẫn-và-tài-liệu-tham-khảo)

## Điểm nổi bật

| | Nội dung |
|---|---|
| **Đơn vị kết quả là khoảnh khắc** | Kết quả là một khoảng thời gian gồm một hoặc nhiều cảnh quay liên tiếp, không phải một khung hình rời rạc. |
| **Quy tắc tường minh** | Các bước kinh nghiệm của hai hệ thống xuất phát được thay bằng công thức định nghĩa đầy đủ: chuẩn hóa điểm trên toàn kho, ngưỡng nhiễu theo số cảnh, quy hoạch động. |
| **Mô tả nhiều diễn biến** | Câu dạng "…, then …" được tách thành các phần và căn chỉnh theo đúng thứ tự trên **toàn kho**, không cần người dùng chọn trước một khung hình mốc. |
| **Tìm kiếm tương tác** | Tìm cảnh tương tự, tìm bằng ảnh tải lên, tìm quanh một khung hình mốc, phản hồi liên quan theo mô hình Bayes và phản hồi giả liên quan có điều kiện. |
| **Vận hành trên một máy cá nhân** | Tính điểm chính xác trên toàn kho mất khoảng 32 ms cho mỗi mô hình; mọi thao tác phía máy chủ dưới 0,35 giây ở phân vị 95. |
| **Kiểm chứng nhiều tầng** | 10 phép kiểm tra toàn vẹn chỉ mục, 406 trường hợp kiểm thử tự động và 33 kịch bản đầu cuối trên giao diện, tất cả đều đạt. |

## Bài toán và phạm vi

Cho kho video $\mathcal V$ và truy vấn văn bản $q$, hệ thống trả về $K$ khoảnh khắc
$m=(v,a,b)$, với $0\le a<b\le T_v$, sắp theo mức liên quan giảm dần. Độ khớp thời gian giữa một
khoảng dự đoán và một khoảng tham chiếu được đo bằng tỉ lệ giao trên hợp theo thời gian (tIoU).

| Khía cạnh | Trong phạm vi | Ngoài phạm vi |
|---|---|---|
| Dữ liệu | 873 video AIC 2026, khoảng 130,6 giờ | Video ngoài kho đã xử lý |
| Bằng chứng | Đặc trưng ảnh SigLIP 2 và BEiT-3 của khung hình đại diện | Nhận dạng chữ, tiếng nói, mô tả ảnh tự động, phát hiện đối tượng |
| Truy vấn | Mô tả tiếng Anh; ảnh do người dùng tải lên | Dịch tự động bên trong hệ thống |
| Mô hình | Trọng số đã huấn luyện sẵn | Huấn luyện hoặc tinh chỉnh lại |
| Đánh giá | Kiểm thử chức năng, toàn vẹn dữ liệu và hiệu năng | Đo chất lượng truy hồi trên tập truy vấn có nhãn |

Thống kê kho sau bước chuẩn bị:

| Đại lượng | Giá trị |
|---|---:|
| Số video (10 nhóm, L21 đến L30) | 873 |
| Tổng thời lượng | ≈ 130,6 giờ |
| Số cảnh quay | 97 811 |
| Số khung hình đại diện | 335 477 |
| Khung hình đại diện trung bình mỗi cảnh | 3,43 |
| Trung vị khoảng cách giữa hai khung hình liên tiếp | 1,56 giây |

## Phương pháp

### Biểu diễn ảnh và văn bản

Mỗi mô hình là một bộ mã hóa kép: vectơ ảnh của toàn kho được tính một lần, còn khi tìm kiếm
chỉ cần mã hóa câu truy vấn rồi thực hiện một phép nhân ma trận với vectơ. Hai mô hình thuộc hai
không gian riêng, nên chỉ các dãy điểm đã chuẩn hóa mới được kết hợp với nhau.

| Đặc điểm | SigLIP 2 | BEiT-3 |
|---|---|---|
| Phiên bản | So400m, mảnh 16×16 | Large, mảnh 16×16, tinh chỉnh truy hồi trên COCO |
| Kích thước ảnh | 384×384 | 384×384 |
| Số chiều vectơ | 1152 | 1024 |
| Mục tiêu học chính | Đối sánh sigmoid theo cặp | Dự đoán token bị che, tinh chỉnh tương phản |

<p align="center">
  <img src="docs/assets/dual-encoder.png" width="640" alt="Nguyên lý đối sánh ảnh và truy vấn bằng bộ mã hóa kép">
  <br><sub><b>Hình 2.</b> Đối sánh ảnh và truy vấn bằng bộ mã hóa kép.</sub>
</p>

### Điểm bằng chứng

Điểm cosine của mỗi mô hình được chuẩn hóa theo phân bố trên toàn bộ $N$ khung hình, kết hợp có
trọng số rồi chuẩn hóa lại để mọi ngưỡng phía sau dùng chung một thang đo:

$$
z_i^{(e)}=\frac{s_i^{(e)}-\mu_e}{\sigma_e},\qquad
F_i=w\,z_i^{(S)}+(1-w)\,z_i^{(B)},\qquad
E_i=\frac{F_i-\mu_F}{\sigma_F}.
$$

### Từ khung hình đến khoảnh khắc

1. **Điểm cảnh quay:** $C_h=\max_{i\in\mathcal I_h}E_i$.
2. **Ngưỡng nhiễu** theo số cảnh $n_v$ của video (xấp xỉ Blom cho kỳ vọng của cực đại):
   $\tau_v=\max\{0,\Phi^{-1}((n_v-0{,}375)/(n_v+0{,}25))\}$.
3. **Khoảnh khắc ứng viên:** gộp các cảnh liên tiếp có $C_h>\tau_v$; điểm có thêm số hạng
   tương phản với tối đa ba cảnh mỗi phía, $\gamma(\overline C_{\mathrm{in}}-\overline C_{\mathrm{out}})$.
4. **Căn chỉnh nhiều phần** bằng quy hoạch động, độ phức tạp $O(JH)$, với mức phạt $\lambda$
   cho mỗi giây cách biệt và cửa sổ cứng $W$.
5. **Tinh chỉnh ranh giới** tới vị trí bằng chứng tăng mạnh nhất ở cảnh đầu và giảm mạnh nhất ở cảnh cuối.

<table>
<tr>
<td width="50%"><img src="docs/assets/moment-proposals.png" alt="Gộp cảnh vượt ngưỡng nhiễu thành khoảnh khắc ứng viên"><br><sub><b>Hình 3.</b> Gộp các cảnh liên tiếp vượt ngưỡng nhiễu thành khoảnh khắc ứng viên.</sub></td>
<td width="50%"><img src="docs/assets/multi-part-alignment.png" alt="Căn chỉnh truy vấn hai phần trên năm cảnh"><br><sub><b>Hình 4.</b> Căn chỉnh một truy vấn hai phần trên năm cảnh của cùng video.</sub></td>
</tr>
</table>

<p align="center">
  <img src="docs/assets/boundary-refinement.png" width="640" alt="Tinh chỉnh ranh giới trong cảnh đầu và cảnh cuối">
  <br><sub><b>Hình 5.</b> Tinh chỉnh ranh giới trong cảnh đầu và cảnh cuối của một khoảnh khắc.</sub>
</p>

### Tinh chỉnh dựa trên tương tác

<p align="center">
  <img src="docs/assets/interaction-loop.png" width="640" alt="Các thao tác tinh chỉnh xuất phát từ một khoảnh khắc">
  <br><sub><b>Hình 6.</b> Mỗi thao tác tinh chỉnh tạo một lượt kết quả mới trong cùng cuộc tìm kiếm.</sub>
</p>

| Cơ chế | Nguyên lý |
|---|---|
| Phản hồi giả liên quan (PRF) | Mở rộng truy vấn theo Rocchio từ 5 kết quả đầu, chỉ chạy khi điểm đầu vượt $\sqrt{2\ln N}\approx 5{,}05$ |
| Tìm cảnh tương tự, tìm bằng ảnh | Dùng vectơ ảnh thay cho vectơ văn bản, giữ nguyên các bước còn lại |
| Tìm quanh mốc | Giới hạn trong video chứa mốc và buộc khoảnh khắc chứa mốc |
| Phản hồi liên quan trực tiếp | Cập nhật Bayes theo mô hình lựa chọn của SOMHunter, tính lại trên 5000 khung hình đầu |

### Năm cấu hình truy hồi

| Cấu hình | Khoảnh khắc | Căn chỉnh | Tương phản, cửa sổ | Ranh giới | PRF | Tên trên giao diện |
|---|:---:|:---:|:---:|:---:|:---:|---|
| `rrf` | | | | | | Frames |
| `v2-moment` | ✓ | | | | | Moments |
| `v2-parts` | ✓ | ✓ | | | | Scenes |
| `v2-full` (mặc định) | ✓ | ✓ | ✓ | ✓ | | Full |
| `v2-full-prf` | ✓ | ✓ | ✓ | ✓ | ✓ | Deep |

Tham số mặc định: $w=0{,}5$, $\gamma=0{,}5$, $\lambda=0{,}01$ mỗi giây, $W=300$ giây, $K=100$,
nhiệt độ phản hồi $\rho=0{,}15$. Các giá trị này chưa được hiệu chỉnh trên tập truy vấn có nhãn.

## Kiến trúc hệ thống

<p align="center">
  <img src="docs/assets/system-architecture.png" width="720" alt="Kiến trúc tổng thể của Kairos">
  <br><sub><b>Hình 7.</b> Máy chủ cục bộ giữ dữ liệu và xử lý truy hồi; dịch vụ mã hóa chạy trên GPU từ xa.</sub>
</p>

- **Máy chủ cục bộ (Python):** máy chủ HTTP đa luồng của thư viện chuẩn, xác thực phiên,
  bộ điều phối, bộ truy hồi khoảnh khắc, chỉ mục FAISS và SQLite, kho ảnh đọc trực tiếp từ tệp TAR.
- **Dịch vụ mã hóa:** sổ tay Colab chạy SigLIP 2 và BEiT-3 trên GPU, công khai qua HTTPS; mỗi phản
  hồi kèm tên và phiên bản mô hình để đối chiếu với tệp kê khai của chỉ mục.
- **Bộ nhớ đệm vectơ truy vấn:** cho phép hệ thống làm việc khi dịch vụ mã hóa không hoạt động.
- **Giao diện web:** HTML, CSS và JavaScript thuần, tổ chức theo lượt hội thoại, có chế độ sáng và tối.

<p align="center">
  <img src="docs/assets/request-sequence.png" width="720" alt="Trình tự xử lý một yêu cầu tìm bằng mô tả văn bản">
  <br><sub><b>Hình 8.</b> Trình tự xử lý một yêu cầu tìm bằng mô tả văn bản.</sub>
</p>

## Kết quả kiểm thử và hiệu năng

<p align="center">
  <img src="docs/assets/test-levels.png" width="720" alt="Bốn tầng kiểm thử và kết quả">
  <br><sub><b>Hình 9.</b> Bốn tầng kiểm thử và kết quả của từng tầng.</sub>
</p>

| Tầng | Dữ liệu | Kết quả |
|---|---|---|
| Toàn vẹn dữ liệu | Chỉ mục thật | 10/10 phép kiểm tra đạt (định danh, số chiều, độ dài vectơ, thứ tự, kho ảnh) |
| Kiểm thử tự động | Dữ liệu tổng hợp có đáp án | 406/406 đạt; quy hoạch động khớp lời giải vét cạn trên 176 bài toán ngẫu nhiên |
| Kiểm thử đầu cuối | Chỉ mục thật, Chromium qua Playwright | 33/33 kịch bản đạt, không có lỗi JavaScript |
| Hiệu năng | Chỉ mục thật, CPU Intel Core i7-13620H | Mọi thao tác phía máy chủ dưới 0,35 giây ở phân vị 95 |

| Đại lượng | Trung vị | Phân vị 95 |
|---|---:|---:|
| Tính điểm toàn kho cho một mô hình | 32 ms | 50 ms |
| Cấu hình Full, truy vấn hai phần | 282 ms | 295 ms |
| Cấu hình Deep, truy vấn hai phần | 302 ms | 321 ms |
| Tìm cảnh tương tự | 105 ms | 124 ms |
| Tìm quanh mốc | 201 ms | 216 ms |
| Phản hồi trực tiếp | 154 ms | 164 ms |

<p align="center">
  <img src="docs/assets/latency.png" width="620" alt="Trung vị thời gian xử lý phía máy chủ">
  <br><sub><b>Hình 10.</b> Trung vị thời gian xử lý phía máy chủ trên chỉ mục 335 477 khung hình.</sub>
</p>

> [!NOTE]
> Trong lượt đo, dịch vụ mã hóa không chạy; vectơ truy vấn được lấy từ bộ nhớ đệm, nên thời gian
> trên chưa gồm thời gian mã hóa qua mạng. Các kết quả chứng minh tính đúng của quy trình, không
> phải độ chính xác truy hồi.

## Cài đặt và vận hành

**Yêu cầu:** Python 3.12, [uv](https://docs.astral.sh/uv/), khoảng 1,5 GB RAM cho hai ma trận
đặc trưng, khoảng 51 GB đĩa nếu tải kho ảnh để hiển thị, và một tài khoản Google Colab có GPU cho
dịch vụ mã hóa.

```powershell
# 1. Cài môi trường, xây chỉ mục và tải kho ảnh (một lần)
uv sync --extra dev --extra retrieval
$env:HF_TOKEN = "<token có quyền đọc các kho dữ liệu của dự án>"
uv run python scripts/build_retrieval_index.py --output-dir indexes/dev
uv run python scripts/download_keyframes.py --workers 8

# 2a. Chạy với bộ nhớ đệm truy vấn, không cần Colab
uv run python scripts/serve_ui.py --offline

# 2b. Chạy với dịch vụ mã hóa (mở notebooks/retrieval/query-encoder-server.ipynb trên Colab trước)
$env:ENCODER_KEY = "<khóa do sổ tay in ra>"
uv run python scripts/serve_ui.py --encoder-url <ENCODER_URL>
```

Giao diện chạy tại `http://127.0.0.1:8800`. Tài khoản quản trị là `admin`, mật khẩu đặt qua
`--admin-password` hoặc biến môi trường `KAIROS_ADMIN_PASSWORD`; nếu không đặt, máy chủ sinh một mật
khẩu ngẫu nhiên và in ra khi khởi động. Hướng dẫn chi tiết: [docs/demo.md](docs/demo.md) và
[docs/retrieval-experiments.md](docs/retrieval-experiments.md).

### Dữ liệu và sổ tay trích xuất

| Thành phần | Kho dữ liệu Hugging Face | Sổ tay |
|---|---|---|
| Khung hình đại diện | `aqpahm/aic2026-keyframes-transnetv2` | [`extract-kf-transnetv2.ipynb`](notebooks/ingestion/extract-kf-transnetv2.ipynb) |
| Đặc trưng SigLIP 2 | `aqpahm/aic2026-visual-siglip2-so400m` | [`ingest-visual-siglip2-so400m.ipynb`](notebooks/ingestion/ingest-visual-siglip2-so400m.ipynb) |
| Đặc trưng BEiT-3 | `aqpahm/aic2026-visual-beit3-large-coco-retrieval` | [`ingest-visual-beit3-large-coco-retrieval.ipynb`](notebooks/ingestion/ingest-visual-beit3-large-coco-retrieval.ipynb) |
| Dịch vụ mã hóa truy vấn | — | [`query-encoder-server.ipynb`](notebooks/retrieval/query-encoder-server.ipynb) |

Lược đồ dữ liệu và quy ước sổ tay: [docs/data-contracts.md](docs/data-contracts.md),
[docs/ingestion-standard.md](docs/ingestion-standard.md), [notebooks/README.md](notebooks/README.md).

### Kiểm tra chất lượng

Các bước dưới đây chạy trong CI cho mọi pull request và phải đạt trước khi hợp nhất mã:

```powershell
uv run python scripts/check_notebooks.py   # sổ tay sạch output, không chứa bí mật
uv run ruff check .                        # quy tắc mã nguồn
uv run ruff format --check .               # định dạng
uv run pytest                              # 406 trường hợp kiểm thử
```

## Cấu trúc kho mã

```text
multimedia-video-rag/
├── src/multimedia_video_rag/
│   ├── ingestion/            # Lược đồ và kiểm tra sản phẩm trích xuất
│   └── retrieval/            # Chỉ mục, tính điểm, khoảnh khắc, căn chỉnh, phản hồi, giao diện web
├── scripts/                  # Xây chỉ mục, tải ảnh, máy chủ web, kiểm tra nhanh, công cụ đánh giá
├── notebooks/
│   ├── ingestion/            # Phát hiện cảnh, chọn khung hình, trích đặc trưng (Colab/Kaggle)
│   └── retrieval/            # Dịch vụ mã hóa truy vấn trên GPU
├── tests/                    # 406 trường hợp kiểm thử pytest
├── docs/                     # Hướng dẫn vận hành, lược đồ dữ liệu, kế hoạch và ghi chép nghiên cứu
│   └── assets/               # Hình minh họa dùng trong README
├── report-do-an/             # Mã nguồn LaTeX của báo cáo đồ án
├── AGENTS.md                 # Quy ước làm việc của kho mã
└── pyproject.toml
```

| Mô-đun chính | Vai trò |
|---|---|
| `retrieval/pipeline.py` | Điểm bằng chứng, ngưỡng nhiễu, tạo, căn chỉnh và xếp hạng khoảnh khắc |
| `retrieval/alignment.py` | Quy hoạch động căn chỉnh truy vấn nhiều phần |
| `retrieval/feedback.py` | Phản hồi liên quan theo mô hình Bayes |
| `retrieval/query_structure.py` | Tách truy vấn thành các phần theo luật |
| `retrieval/system.py` | Tính điểm toàn kho trên hai ma trận FP16 |
| `retrieval/build.py`, `search.py` | Xây và đọc chỉ mục FAISS, SQLite, tệp kê khai |
| `retrieval/query_vectors.py`, `remote_encoder.py` | Bộ nhớ đệm vectơ và kết nối dịch vụ mã hóa |
| `retrieval/auth.py`, `ui.html`, `scripts/serve_ui.py` | Đăng nhập, giao diện và máy chủ web |

`data/`, `indexes/`, `artifacts/` và `models/` không được đưa vào kho mã: dữ liệu video, khung hình,
vectơ, chỉ mục, khóa truy cập và câu hỏi của Ban tổ chức đều được giữ ngoài repository.

## Báo cáo đồ án

**Bản PDF hoàn chỉnh:** [`report-do-an/DACS-KHDL_HK261_L01_2412939_PhamAnhQuoc_TruyHoiKhoanhKhacVideo.pdf`](report-do-an/DACS-KHDL_HK261_L01_2412939_PhamAnhQuoc_TruyHoiKhoanhKhacVideo.pdf)

Mã nguồn LaTeX của báo cáo nằm trong [`report-do-an/`](report-do-an/), gồm 6 chương, 23 hình, 21
bảng, 2 thuật toán và 30 tài liệu tham khảo. Cách biên dịch: [report-do-an/README.md](report-do-an/README.md).

| Chương | Nội dung |
|---|---|
| 1. Giới thiệu đề tài | Bối cảnh, mục tiêu, phạm vi và đóng góp |
| 2. Cơ sở lý thuyết | Bài toán, độ đo tIoU và R@K, bộ mã hóa kép, SigLIP 2, BEiT-3, công trình liên quan |
| 3. Phương pháp | Chuẩn bị dữ liệu, điểm bằng chứng, khoảnh khắc, căn chỉnh, tương tác, cấu hình |
| 4. Thiết kế và hiện thực | Yêu cầu, kiến trúc, các thành phần, giao diện người dùng |
| 5. Kiểm thử | Toàn vẹn dữ liệu, kiểm thử tự động, đầu cuối, hiệu năng |
| 6. Kết luận | Kết quả, hạn chế, hướng phát triển |
| Phụ lục | Giả mã thuật toán, tổ chức mã nguồn và vận hành |

## Hạn chế và hướng phát triển

<p align="center">
  <img src="docs/assets/roadmap.png" width="720" alt="Ba giai đoạn phát triển tiếp theo">
  <br><sub><b>Hình 11.</b> Ba giai đoạn phát triển tiếp theo.</sub>
</p>

- **Chưa đo chất lượng truy hồi:** cần gán nhãn khoảnh khắc đúng cho 86 câu hỏi KIS và QA rồi đo
  R@K và tIoU cho năm cấu hình.
- **Tham số chưa hiệu chỉnh:** $w$, $\gamma$, $\lambda$, $W$ cần được chọn trên một tập phát triển riêng.
- **Chỉ dựa trên đặc trưng ảnh:** nội dung chỉ có trong lời nói hoặc chữ trên màn hình nằm ngoài khả năng của hệ thống.
- **Ranh giới còn thô:** độ phân giải thời gian bị giới hạn bởi khoảng cách giữa hai khung hình đại diện.

## Trích dẫn và tài liệu tham khảo

```bibtex
@misc{pham2026kairos,
  author       = {Phạm Anh Quốc},
  title        = {Truy hồi khoảnh khắc video dựa trên mô tả ngôn ngữ tự nhiên},
  howpublished = {Đồ án cơ sở trong Khoa học dữ liệu, Khoa Khoa học Ứng dụng,
                  Trường Đại học Bách khoa, ĐHQG-HCM},
  year         = {2026},
  note         = {Giảng viên hướng dẫn: PGS. TS. Phan Thành An, TS. Lê Xuân Đại}
}
```

Các công trình nền tảng chính:

- H.-L. Tran *et al.*, "Towards efficient and robust moment retrieval system: A unified framework for multi-granularity models and temporal reranking," arXiv:2504.08384, 2025.
- T.-A. Nguyen-Nhu *et al.*, "A lightweight moment retrieval system with global re-ranking and robust adaptive bidirectional temporal search," arXiv:2504.09298, 2025.
- M. Tschannen *et al.*, "SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features," arXiv:2502.14786, 2025.
- W. Wang *et al.*, "Image as a foreign language: BEiT pretraining for vision and vision-language tasks," CVPR 2023.
- M. Kratochvíl, P. Veselý, F. Mejzlík, J. Lokoč, "SOM-Hunter: Video browsing with relevance-to-SOM feedback loop," MMM 2020.
- M. Zheng *et al.*, "Training-free video temporal grounding using large-scale pre-trained models," ECCV 2024.

Danh mục đầy đủ 30 tài liệu nằm trong [`report-do-an/references.tex`](report-do-an/references.tex).

---

<sub>Kairos là sản phẩm của một đồ án học thuật. Dữ liệu video thuộc Ban tổ chức AI Challenge TP. Hồ Chí Minh 2026; ảnh chụp giao diện trong báo cáo chỉ nhằm minh họa hệ thống.</sub>
