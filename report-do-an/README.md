# Báo cáo đồ án: Truy hồi khoảnh khắc video dựa trên mô tả ngôn ngữ tự nhiên

Thư mục này chứa mã nguồn LaTeX của báo cáo đồ án cơ sở trong Khoa học dữ liệu (Khoa Khoa học
Ứng dụng, Trường Đại học Bách khoa, ĐHQG-HCM, học kỳ 261) về hệ thống **Kairos**. Mô tả tổng quan
về hệ thống và kho mã nằm trong [README của repository](../README.md).

## Nội dung báo cáo

| Phần | Tệp | Nội dung |
|---|---|---|
| Trang bìa | `frontmatter/cover.tex` | Thông tin trường, đề tài, giảng viên hướng dẫn và sinh viên |
| Lời cảm ơn, tóm tắt | `frontmatter/acknowledgements.tex`, `frontmatter/abstract.tex` | Lời cảm ơn; tóm tắt và từ khóa |
| Danh mục | `main.tex`, `frontmatter/abbreviations.tex` | Mục lục, danh sách hình, danh sách bảng, danh mục từ viết tắt |
| Chương 1 | `chapters/chapter-01.tex` | Giới thiệu đề tài: bối cảnh, mục tiêu, phạm vi, đóng góp |
| Chương 2 | `chapters/chapter-02.tex` | Cơ sở lý thuyết và công trình liên quan |
| Chương 3 | `chapters/chapter-03.tex` | Phương pháp truy hồi khoảnh khắc video |
| Chương 4 | `chapters/chapter-04.tex` | Thiết kế và hiện thực hệ thống |
| Chương 5 | `chapters/chapter-05.tex` | Kiểm thử và đánh giá vận hành |
| Chương 6 | `chapters/chapter-06.tex` | Kết luận và hướng phát triển |
| Tài liệu tham khảo | `references.tex` | 30 tài liệu, chuẩn IEEE, đánh số theo thứ tự trích dẫn |
| Phụ lục | `chapters/appendix.tex` | Giả mã thuật toán; tổ chức mã nguồn và vận hành |

Báo cáo gồm 23 hình, 21 bảng và 2 thuật toán. Toàn bộ sơ đồ được vẽ bằng TikZ trong `figures/`,
dùng chung một hệ kiểu khai báo ở phần đầu `main.tex` (các kiểu `box`, `boxg`, `boxa`, `boxn`,
`flow`, `group`, `note` và macro biểu tượng `\ficon`, `\topicon`).

## Cấu trúc thư mục

```text
report-do-an/
├── main.tex                  # Phần đầu, hệ kiểu chung, thứ tự các phần
├── frontmatter/              # Bìa, lời cảm ơn, tóm tắt, từ viết tắt
├── chapters/                 # Sáu chương và phụ lục
├── figures/                  # Hình TikZ; figures/screens/ chứa ảnh chụp giao diện (không đưa lên repo)
├── references.tex            # Danh mục tài liệu tham khảo
├── script-thuyet-trinh-10-phut.md   # Kịch bản thuyết trình
├── build.ps1                 # Biên dịch ba lượt XeLaTeX
└── *.png                     # Logo, khung hoa văn trang bìa, logo đầu trang
```

## Biên dịch

**Yêu cầu:** một bản phân phối TeX có XeLaTeX (MiKTeX hoặc TeX Live) cùng các gói `fontspec`,
`unicode-math`, `fontawesome5`, `tikz`, `colortbl`, `algorithmicx`, `fancyvrb`; phông chữ
Times New Roman và TeX Gyre Termes Math.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1
```

Tập lệnh chạy XeLaTeX ba lượt để ổn định mục lục, số trang và tham chiếu chéo, và ghi kết quả vào
`build/main.pdf` (khoảng 60 trang).

> [!IMPORTANT]
> Bốn ảnh chụp giao diện trong `figures/screens/` (`login.png`, `mode.png`, `results.png`,
> `detail.png`) chứa khung hình của bộ dữ liệu AIC 2026, nên không được đưa lên kho mã công khai.
> Để biên dịch, chụp lại các màn hình này từ giao diện Kairos đang chạy và đặt vào thư mục trên
> với đúng tên tệp.

## Quy ước trình bày

- Chữ thân bài Times New Roman 13 pt, giãn dòng 1,15; lề trái và phải 2,75 cm, lề trên và dưới 2,5 cm.
- Công thức dùng phông TeX Gyre Termes Math để khớp với chữ thân bài.
- Bảng kẻ lưới, dòng tiêu đề nền xanh nhạt; mọi tham chiếu chéo đều có liên kết.
- Phần đầu đánh số trang La Mã, nội dung chính đánh số từ 1.
- Dòng cuối của mỗi đoạn dài ít nhất một phần tư dòng, nhờ thiết lập `\parfillskip`.
