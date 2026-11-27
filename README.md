# Hệ thống Gợi ý Phim Dựa trên Nội dung (4 Thế hệ NLP)

Ứng dụng Web Demo bằng **Streamlit** phục vụ đồ án môn Khai phá Dữ liệu (*Data Mining*): **Xây dựng hệ thống gợi ý phim dựa trên nội dung và thực nghiệm đối chiếu 4 phương pháp biểu diễn văn bản (`TF-IDF`, `Doc2Vec`, `Bi-LSTM`, `LLM Embedding`)** trên tập dữ liệu MovieLens kết hợp tóm tắt cốt truyện TMDb/IMDb.

---

## 1. Cấu trúc thư mục tích hợp

```text
cmu-movie-recommender/
├── app.py                        # Ứng dụng Streamlit chính (3 Tabs: Đơn lẻ, Song song 4 cột, Benchmark)
├── requirements.txt              # Danh sách thư viện Python cần cài đặt
├── README.md                     # Tài liệu hướng dẫn tích hợp & chạy hệ thống
├── src/
│   ├── __init__.py
│   ├── config.py                 # Đường dẫn dữ liệu & bảng đăng ký 4 mô hình (MODEL_REGISTRY)
│   ├── recommender.py            # Động cơ truy xuất Cosine Similarity, L2-norm, tính Jaccard & Latency
│   └── ui_components.py          # Movie Cards, badge thể loại trùng khớp, biểu đồ Altair
├── data/                         # (Git-ignored) Đặt dữ liệu đầu vào & file benchmark từ Drive vào đây
│   ├── movies_master.csv         # Bắt buộc: 6.096 phim (index cố định 0..6095)
│   └── benchmark_all_4models.csv # Tùy chọn: Bảng tổng hợp chỉ số để hiển thị ở Tab 3
└── embeddings/                   # (Git-ignored) Đặt ma trận vector của 4 mô hình vào đây
    ├── tfidf_matrix.npz          # (6096, 10000) - Sparse CSR matrix
    ├── doc2vec_embeddings.npy    # (6096, 256)   - Dense float32 matrix
    ├── bilstm_embeddings.npy     # (6096, 256)   - Dense float32 matrix
    └── llm_embeddings.npy        # (6096, 384)   - Dense float32 matrix
```

---

## 2. Quy chuẩn tích hợp cho từng thành viên

Để `app.py` tự động nhận diện và chạy trơn tru tất cả mô hình, đầu ra của các thành viên từ Google Drive (`MovieRec_Shared_Data/Dataset/`) cần tuân thủ đúng tên file và thứ tự dòng (`index 0..N-1`) khớp với `movies_master.csv`:

| Thành viên | Vai trò | File bàn giao | Thư mục đích khi chạy Web | Ghi chú tích hợp |
|---|---|---|---|---|
| **Bảo** | Tiền xử lý dữ liệu & Doc2Vec / LLM | `movies_master.csv`, `doc2vec_embeddings.npy`, `llm_embeddings.npy` | `data/` và `embeddings/` | `movies_master.csv` cần có các cột: `movie_id`, `title_raw`, `title_clean`, `release_year`, `genres`, `overview`, `split`. |
| **Danh** | TF-IDF Baseline & Bi-LSTM | `tfidf_matrix.npz`, `bilstm_embeddings.npy` | `embeddings/` | Ma trận có số hàng bằng đúng số dòng của `movies_master.csv`. `recommender.py` tự động chuẩn hóa L2 nếu vector chưa chuẩn hóa. |
| **Sĩ** | Đánh giá Thực nghiệm | `benchmark_all_4models.csv` | `data/` | Tab 3 tự đọc các cột `model`, `embedding_dim`, `precision_at_5_mean`, `recall_at_5_mean`, `ndcg_at_5_mean`, `mean_jaccard_at_5`, `latency_mean_ms`, `latency_p95_ms`, `offline_indexing_ms`. |
| **Huy** | Giao diện Streamlit & Tích hợp | `app.py`, `src/*.py`, `README.md` | Gốc dự án | Dùng `@st.cache_data` và `@st.cache_resource` để nạp sẵn RAM; hỗ trợ chạy kể cả khi chỉ mới có 1 vài mô hình trong `embeddings/`. |

### Nếu muốn thêm mô hình mới
Chỉ cần bổ sung 1 mục vào `MODEL_REGISTRY` trong `src/config.py` (chỉ rõ `file`, `kind` là `"sparse"` hoặc `"dense"`, `dim`, `description`), `app.py` sẽ tự động hiển thị thêm cột và tùy chọn mới mà không cần sửa code giao diện.

---

## 3. Hướng dẫn cài đặt và chạy thử trên máy (Local)

### Bước 1: Tạo môi trường ảo và cài thư viện
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Bước 2: Tải dữ liệu từ Google Drive chung
Tải các file sau từ thư mục `MovieRec_Shared_Data/Dataset/` về đúng thư mục trong project:
- Đặt `movies_master.csv` và `benchmark_all_4models.csv` vào `data/`
- Đặt `tfidf_matrix.npz`, `doc2vec_embeddings.npy`, `bilstm_embeddings.npy`, `llm_embeddings.npy` vào `embeddings/`

### Bước 3: Khởi chạy ứng dụng Streamlit
```bash
streamlit run app.py
```
Mở trình duyệt tại địa chỉ `http://localhost:8501`.

---

## 4. Các tính năng chính trên Giao diện Web

1. **Tab 1 — Gợi ý Đơn lẻ (Single Model Explorer):** Tìm kiếm phim trong danh mục 6.096 phim, chọn 1 trong 4 mô hình, xem Top N Movie Cards kèm điểm Cosine (%), độ trễ phản hồi (ms) và làm nổi bật màu xanh các thể loại trùng khớp với phim gốc.
2. **Tab 2 — Đối chiếu Song song (4 Mô hình):** Chia 4 cột tương ứng `TF-IDF | Doc2Vec | Bi-LSTM | LLM-MiniLM` cho cùng một phim truy vấn, hiển thị số lượng phim khớp thể loại (`Match: X/5 phim`), Jaccard trung bình và Latency của từng mô hình.
3. **Tab 3 — Bảng tổng hợp Thực nghiệm (Benchmark Dashboard):** Hiển thị bảng số liệu thực nghiệm trên tập Test (915 phim) cùng biểu đồ cột nhóm so sánh `Precision@5`, `NDCG@5`, `Jaccard@5` và biểu đồ đánh đổi Độ chính xác vs. Độ trễ.
