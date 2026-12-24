# Kế Hoạch Triển Khai: Local Plagiarism & AI Checker (VI/EN)

> **Kiến trúc mục tiêu:** Local-First, Server-Ready, Bilingual (Tiếng Việt & Tiếng Anh), No-Repository, Adaptive ML với chuẩn **ONNX (`SCHEMA_VERSION = 1`)**, đóng gói Portable (`PyInstaller --onedir`) và cập nhật model từ xa an toàn.

---

## 1. Cấu trúc thư mục & Dependencies

### 1.1. Cây thư mục dự án

```text
plagiarism-ai-checker/
├── AGENTS.md                           # Quy tắc dự án (bắt buộc tuân thủ)
├── implementation_plan.md              # Tài liệu thiết kế kiến trúc này
├── .env.example                        # Biến môi trường mẫu (DATABASE_URL, feature flags, update URL)
├── pyproject.toml                      # Cấu hình pytest, ruff, metadata Python 3.11+
├── requirements.txt                    # Dependencies bắt buộc (nhẹ, khởi động nhanh)
├── requirements-optional.txt           # Dependencies tùy chọn nặng (embeddings / local LM)
│
├── backend/
│   ├── __init__.py
│   ├── main.py                         # Điểm vào FastAPI, mount frontend/dist, lifespan, shutdown
│   ├── launcher.py                     # Desktop launcher: tìm port trống, tạo session token, mở browser
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py                   # Pydantic Settings + phân giải đường dẫn Dev / PyInstaller (_MEIPASS)
│   │   ├── auth.py                     # RequestContext, get_current_context (Server-Ready), session token guard
│   │   ├── database.py                 # SQLAlchemy engine, SessionLocal, init_db (SQLite via DATABASE_URL)
│   │   └── models.py                   # ORM models: FeedbackSample, WebCache, ModelVersion
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── schemas.py                  # Pydantic v2 Request/Response contracts
│   │   ├── routes_analyze.py           # POST /api/analyze (và upload text/docx/pdf đọc trong RAM)
│   │   ├── routes_feedback.py          # POST /api/feedback
│   │   ├── routes_ml.py                # /api/ml/retrain, export-feedback, import-feedback, check-update
│   │   └── routes_system.py            # /api/health, /api/auth/session, /api/system/shutdown
│   │
│   ├── engines/
│   │   ├── __init__.py
│   │   ├── language.py                 # Nhận diện ngôn ngữ nhẹ (VI/EN/Mixed) dựa trên dấu tiếng Việt & tần suất từ
│   │   ├── splitter.py                 # Tách câu song ngữ VI/EN bảo toàn tuyệt đối span (start_idx, end_idx)
│   │   ├── section_filter.py           # Nhận diện vùng Mục lục (TOC) & Tài liệu tham khảo (References) không cắt raw_text
│   │   ├── lexicons/
│   │   │   ├── vi_markers.json         # Từ nối khuôn mẫu AI & stopwords Tiếng Việt
│   │   │   └── en_markers.json         # Từ nối khuôn mẫu AI & stopwords Tiếng Anh
│   │   ├── ai_detector.py              # Trích xuất đặc trưng -> ONNX Runtime inference -> giải thích ai_reasons[]
│   │   ├── local_corpus.py             # Check đạo văn nội bộ offline (storage/corpus/) bằng TF-IDF n-gram (+ embedding tùy chọn)
│   │   ├── plagiarism.py               # Điều phối Local Corpus + Web sampling, chuẩn hóa hash, web_cache & tính similarity
│   │   ├── web_search.py               # Provider adapter (mặc định ddgs; tùy chọn serper/tavily qua .env; hỗ trợ tắt hẳn)
│   │   ├── text_extract.py             # Đọc .txt/.docx/.pdf (pymupdf) trong RAM, giữ nguyên văn bản gốc (không xóa TOC/Ref)
│   │   └── optional_heavy.py           # Wrapper lazy-load cho embedding/perplexity (gated qua .env flags)
│   │
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── features.py                 # SCHEMA_VERSION = 1, FEATURE_NAMES cố định (16 features), extractor
│   │   ├── knn_memory.py               # Tính điểm k-NN Vector Memory từ feedback_samples (chống data leakage)
│   │   ├── inference.py                # Load & cache onnxruntime.InferenceSession (hot-reload khi đổi model)
│   │   ├── trainer.py                  # Huấn luyện LightGBM/Sklearn -> skl2onnx -> Champion vs Challenger gate
│   │   ├── updater.py                  # Kiểm tra & tải model_active.onnx từ xa (verify schema_version & SHA-256)
│   │   └── seed_model/                 # Read-only seed artifacts đóng gói kèm PyInstaller
│   │       ├── model_seed.onnx
│   │       └── version.json
│   │
│   └── tests/
│       ├── __init__.py
│       ├── golden_dataset.json         # Bộ kiểm thử chuẩn (CẤM tuyệt đối đưa vào tập train)
│       ├── fixtures/                   # Mẫu văn bản thật (VI + EN) cho train_seed_model.py (tách biệt hoàn toàn Golden Set)
│       │   └── seed_train_vi_en.json   # Tập mẫu văn bản thật (Human/AI) song ngữ VI/EN, KHÔNG sinh dữ liệu random/giả
│       ├── test_splitter_offsets.py    # Kiểm thử toàn vẹn raw_text[start_idx:end_idx] == text (VI & EN) & skip TOC/References
│       ├── test_features_schema.py     # Kiểm thử SCHEMA_VERSION = 1, thứ tự & kiểu dữ liệu 16 features + smoothing k-NN
│       ├── test_ai_engine.py           # Kiểm thử ONNX inference (no mock scores)
│       ├── test_plagiarism_cache.py    # Kiểm thử Local Corpus offline, sampling strategy & web_cache theo hash
│       ├── test_trainer_gate.py        # Kiểm thử Champion vs Challenger & cách ly Golden Set
│       └── test_updater.py             # Kiểm thử từ chối lệch schema_version & cập nhật hợp lệ
│
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   ├── tailwind.config.ts
│   ├── index.html
│   ├── src/
│   │   ├── main.tsx
│   │   ├── App.tsx
│   │   ├── api/
│   │   │   └── client.ts               # Fetch wrapper tự động gắn X-Session-Token / credentials
│   │   ├── components/
│   │   │   ├── EditorPane.tsx          # Nhập văn bản / kéo thả file + highlight theo exact [start_idx, end_idx]
│   │   │   ├── SentenceInspector.tsx   # Hiển thị ai_prob, ai_reasons[], matched_source + nút phản hồi Đúng/Sai
│   │   │   ├── SummaryBar.tsx          # Thống kê tổng quan AI %, Plagiarism %, ngôn ngữ, cache hits
│   │   │   └── ModelPanel.tsx          # Nút Retrain, Export/Import Feedback, Check Update ONNX
│   │   └── types/
│   │       └── api.ts                  # TypeScript interfaces khớp 100% với backend/api/schemas.py
│   └── dist/                           # Build production (được FastAPI serve tĩnh)
│
├── storage/                            # Dữ liệu ghi lúc chạy (KHÔNG commit file sinh ra lên git)
│   ├── db/
│   │   └── app.sqlite3                 # SQLite database mặc định
│   ├── corpus/                         # Kho tài liệu đối chiếu nội bộ (.txt/.docx/.pdf) để check đạo văn offline
│   ├── models/
│   │   ├── model_active.onnx           # Model đang chạy hiện tại
│   │   ├── version.json                # Metadata của model_active (version, schema_version, f1, fpr, sha256)
│   │   └── archive/                    # Backup các phiên bản model cũ để rollback khi cần
│   └── logs/
│       └── app.log                     # Rotating file log
│
└── scripts/
    ├── train_seed_model.py             # Tạo model_seed.onnx CHỈ từ văn bản thật trong backend/tests/fixtures/ (tách biệt Golden Set, không sinh dữ liệu random/giả)
    ├── build_portable.ps1              # Build frontend (npm run build) + PyInstaller --onedir
    └── pyinstaller.spec                # Cấu hình đóng gói bundle frontend/dist, lexicons, seed_model
```

---

### 1.2. Python Dependencies (Tách rõ Nhẹ bắt buộc vs Nặng tùy chọn)

#### Nhóm 1: Bắt buộc — Nhẹ (`requirements.txt`)
Đảm bảo thời gian khởi động < 2 giây trên máy cấu hình thấp (RAM 4–8GB, không GPU):

| Thư viện | Phiên bản đề xuất | Vai trò |
| :--- | :--- | :--- |
| `fastapi` | `>=0.115,<1.0` | Web framework & API server |
| `uvicorn[standard]` | `>=0.32,<1.0` | ASGI server chạy nội bộ trên `127.0.0.1` |
| `pydantic` & `pydantic-settings` | `>=2.9,<3.0` | Validation v2 & quản lý `.env` / đường dẫn |
| `sqlalchemy` | `>=2.0,<3.0` | ORM & quản lý SQLite qua `DATABASE_URL` |
| `numpy` | `>=1.26,<3.0` | Tính toán vector đặc trưng, cosine similarity cho k-NN |
| `scikit-learn` | `>=1.5,<2.0` | Pipeline chuẩn hóa, huấn luyện mô hình nhẹ & metric F1/FPR |
| `lightgbm` | `>=4.5,<5.0` | Bộ phân loại Gradient Boosting nhẹ, tốc độ train/infer nhanh |
| `onnxruntime` | `>=1.19,<2.0` | Suy luận model `.onnx` trên CPU không cần PyTorch |
| `skl2onnx` & `onnxmltools` | `>=1.17,<2.0` | Xuất mô hình scikit-learn / LightGBM sang chuẩn ONNX |
| `httpx` | `>=0.27,<1.0` | HTTP client async cho Serper/Tavily API & remote model update |
| `ddgs` | `>=9.0,<10.0` | Provider tìm kiếm web mặc định miễn phí, không cần API key |
| `python-multipart` | `>=0.0.12` | Hỗ trợ upload file `.txt`/`.docx`/`.pdf` đọc trực tiếp từ RAM |
| `pymupdf` & `python-docx` | `>=1.24` / `>=1.1` | Đọc nội dung PDF (hỗ trợ tiếng Việt có dấu chuẩn, ít dính chữ, đọc qua `io.BytesIO` trong RAM) & DOCX |
| `pytest` & `pytest-asyncio` | `>=8.3` | Kiểm thử tự động (Verification Gate) |

#### Nhóm 2: Tùy chọn — Nặng (`requirements-optional.txt`)
**Mặc định tắt hoàn toàn** qua cờ `.env` (`ENABLE_EMBEDDINGS=false`, `ENABLE_PERPLEXITY=false`). Chỉ nạp lười (lazy-import) khi người dùng chủ động cài đặt và bật cờ; nếu thiếu thư viện hoặc hết RAM sẽ tự động fallback về chế độ thống kê nhẹ mà không báo lỗi crash:

| Thư viện | Cờ `.env` kích hoạt | Vai trò |
| :--- | :--- | :--- |
| `sentence-transformers` | `ENABLE_EMBEDDINGS=true` | So khớp ngữ nghĩa (paraphrase plagiarism) cho VI/EN (vd: `paraphrase-multilingual-MiniLM-L12-v2`) |
| `torch` (CPU/CUDA) | `ENABLE_EMBEDDINGS` hoặc `ENABLE_PERPLEXITY` | Backend cho embedding / local perplexity |
| `transformers` | `ENABLE_PERPLEXITY=true` | Tính perplexity cục bộ bằng small LM cho nghiên cứu nâng cao |

---

## 2. Thiết kế Database (SQLAlchemy + SQLite)

### Nguyên tắc bảo mật & No-Repository
1. **Tuyệt đối không lưu toàn văn bài kiểm tra** của người dùng vào SQLite hay ra đĩa.
2. Không có bảng `documents`, `analyses`, hay cột `raw_text` / `sentence_text` trong database.
3. Chỉ lưu **vector đặc trưng số học** (mảng 16 số thực) + **nhãn phản hồi** khi người dùng chủ động nhấn gửi feedback, và **hash SHA-256** của câu chuẩn hóa cho bộ nhớ đệm đạo văn.
4. Kết nối qua biến môi trường `DATABASE_URL` (mặc định `sqlite:///<STORAGE_DIR>/db/app.sqlite3`), sẵn sàng chuyển sang PostgreSQL khi chạy chế độ Server mà không cần đổi ORM logic.

### Chi tiết 3 bảng cốt lõi

#### Bảng 1: `feedback_samples`
Lưu mẫu phản hồi người dùng để phục vụ k-NN Vector Memory và huấn luyện lại ONNX (`trainer.py`).

| Cột | Kiểu SQLAlchemy | Ràng buộc / Index | Mô tả |
| :--- | :--- | :--- | :--- |
| `id` | `Integer` | `PK, autoincrement` | Khóa chính |
| `sample_uuid` | `String(36)` | `Unique, Not Null, Index` | UUIDv4 chống trùng lặp khi export/import giữa các máy |
| `user_id` | `String(64)` | `Not Null, Index` | Lấy từ `get_current_context()` (mặc định `"local_default"`) |
| `schema_version` | `Integer` | `Not Null, Index` | Phiên bản schema đặc trưng (hiện tại `1`) |
| `language` | `String(8)` | `Not Null` | `"vi"`, `"en"`, hoặc `"mixed"` |
| `scope` | `String(16)` | `Not Null` | `"sentence"` hoặc `"document"` |
| `feature_vector_json` | `Text` | `Not Null` | JSON array đúng 16 phần tử `float` theo thứ tự `SCHEMA_VERSION = 1` |
| `label` | `Integer` | `Not Null` | `0` = Human (Con người viết), `1` = AI (AI sinh ra) |
| `predicted_prob` | `Float` | `Nullable` | Xác suất AI mà model dự đoán tại thời điểm gửi feedback |
| `source` | `String(32)` | `Not Null` | `"user_feedback"` hoặc `"imported"` |
| `is_golden` | `Boolean` | `Not Null, Default=False` | Cờ phòng vệ phụ (Golden Set luôn nằm ở file JSON riêng, không lưu vào bảng này) |
| `created_at` | `DateTime(timezone=True)` | `Not Null, Index` | Thời điểm tạo (UTC) |

#### Bảng 2: `web_cache`
Bộ nhớ đệm kết quả kiểm tra đạo văn web theo mã băm của câu đã chuẩn hóa (không lưu câu gốc).

| Cột | Kiểu SQLAlchemy | Ràng buộc / Index | Mô tả |
| :--- | :--- | :--- | :--- |
| `id` | `Integer` | `PK, autoincrement` | Khóa chính |
| `sentence_hash` | `String(64)` | `Unique, Not Null, Index` | SHA-256 hex của câu sau khi chuẩn hóa (lowercase, bỏ khoảng trắng thừa, chuẩn hóa Unicode NFC) |
| `language` | `String(8)` | `Not Null` | Ngôn ngữ câu (`"vi"` / `"en"`) |
| `has_match` | `Boolean` | `Not Null` | `True` nếu có nguồn khớp vượt ngưỡng, `False` nếu cache âm tính |
| `top_similarity` | `Float` | `Not Null, Default=0.0` | Điểm tương đồng cao nhất `[0.0, 1.0]` |
| `matched_url` | `String(2048)` | `Nullable` | URL nguồn khớp cao nhất |
| `matched_title` | `String(512)` | `Nullable` | Tiêu đề trang web khớp |
| `matched_domain` | `String(255)` | `Nullable` | Tên miền nguồn khớp |
| `matched_snippet` | `Text` | `Nullable` | Đoạn trích công khai từ kết quả tìm kiếm (tối đa 300 ký tự, không phải văn bản người dùng) |
| `created_at` | `DateTime(timezone=True)` | `Not Null` | Thời điểm lưu cache (UTC) |
| `expires_at` | `DateTime(timezone=True)` | `Not Null, Index` | Thời điểm hết hạn (TTL: 7 ngày cho hit, 24 giờ cho negative hit) |

#### Bảng 3: `model_versions`
Lịch sử các phiên bản ONNX để theo dõi Champion vs Challenger, kiểm toán cập nhật từ xa và rollback.

| Cột | Kiểu SQLAlchemy | Ràng buộc / Index | Mô tả |
| :--- | :--- | :--- | :--- |
| `id` | `Integer` | `PK, autoincrement` | Khóa chính |
| `model_version` | `String(32)` | `Unique, Not Null` | SemVer hoặc timestamp version (vd: `"1.0.0"`, `"1.0.1-local.20261224"`) |
| `schema_version` | `Integer` | `Not Null` | Khớp `SCHEMA_VERSION` trong `backend/ml/features.py` (`1`) |
| `origin` | `String(32)` | `Not Null` | `"seed"`, `"local_retrain"`, hoặc `"remote_update"` |
| `file_path` | `String(512)` | `Not Null` | Đường dẫn tương đối trong `storage/models/` |
| `sha256` | `String(64)` | `Not Null` | Mã băm SHA-256 của file `.onnx` để kiểm tra toàn vẹn |
| `golden_f1` | `Float` | `Not Null` | Điểm F1 trên `backend/tests/golden_dataset.json` |
| `golden_fpr` | `Float` | `Not Null` | Tỷ lệ False Positive Rate trên Golden Set |
| `train_sample_count` | `Integer` | `Not Null, Default=0` | Số lượng mẫu đã dùng để huấn luyện |
| `is_active` | `Boolean` | `Not Null, Index` | Chỉ duy nhất 1 bản ghi `True` tại một thời điểm |
| `created_at` | `DateTime(timezone=True)` | `Not Null` | Thời điểm tạo / kích hoạt (UTC) |

---

## 3. Danh sách đặc trưng cố định (`SCHEMA_VERSION = 1`)

Tất cả 16 đặc trưng dưới đây được định nghĩa cứng theo thứ tự cố định trong `backend/ml/features.py` (`FEATURE_NAMES: tuple[str, ...]`), xuất ra mảng `np.ndarray` kiểu **`float32`** hình dạng `(N, 16)` (tương ứng `FloatTensorType([None, 16])` trong ONNX).

> **Thiết kế Lightweight-First:** Toàn bộ 16 đặc trưng đều tính toán thuần Python/NumPy/stdlib (`zlib`, `math`, regex Unicode) cho cả **Tiếng Việt** (tách âm tiết/từ có dấu chuẩn NFC) và **Tiếng Anh**, không phụ thuộc vào PyTorch hay LLM nặng. Các mô hình nặng tùy chọn (nếu bật qua `.env`) chỉ dùng cho tầng bổ trợ/tái xếp hạng ngữ nghĩa mà không làm thay đổi vector 16 chiều của `SCHEMA_VERSION = 1`.

| Index | Tên đặc trưng (`FEATURE_NAMES`) | Kiểu | Phạm vi | Công thức sơ bộ & Ý nghĩa song ngữ (VI/EN) |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `lang_id` | `float32` | `{0.0, 0.5, 1.0}` | `0.0` = EN, `1.0` = VI, `0.5` = Mixed. Cho phép cây quyết định (LightGBM) tách ngưỡng tối ưu riêng cho Tiếng Việt và Tiếng Anh. |
| `1` | `sent_word_count` | `float32` | `[0, ∞)` | Số lượng token từ `W_i` trong câu hiện tại. Văn bản AI thường có độ dài câu ổn định quanh vùng 15–28 từ. |
| `2` | `sent_len_zscore` | `float32` | `(-∞, +∞)` | `(W_i - μ_W) / (σ_W + ε)` với `μ_W, σ_W` là trung bình & độ lệch chuẩn độ dài câu trong tài liệu. Đo mức độ bất thường cục bộ của từng câu. |
| `3` | `doc_burstiness_cv` | `float32` | `[0, ∞)` | Hệ số biến thiên độ dài câu (Burstiness): `σ_W / (μ_W + ε)` trên cửa sổ tài liệu. Người viết có burstiness cao hơn rõ rệt so với AI. |
| `4` | `doc_burstiness_fano` | `float32` | `[0, ∞)` | Nhịp điệu biến thiên giữa các câu liền kề: `mean(|W_k - W_{k-1}|) / (μ_W + ε)`. Bắt hiện tượng "đều nhịp" đặc trưng của LLM. |
| `5` | `mattr_50` | `float32` | `[0.0, 1.0]` | Moving-Average Type-Token Ratio trên cửa sổ trượt 50 từ: `mean(|unique(win)| / |win|)`. Bất biến theo độ dài văn bản, hoạt động tốt trên cả âm tiết VI và từ EN. |
| `6` | `hapax_ratio` | `float32` | `[0.0, 1.0]` | Tỷ lệ từ xuất hiện đúng 1 lần (Hapax Legomena): `count(freq == 1) / max(N_tokens, 1)`. Người viết tự nhiên thường có độ đa dạng từ hiếm khác AI. |
| `7` | `zlib_compression_ratio` | `float32` | `(0.0, 1.5]` | `len(zlib.compress(utf8_bytes, level=6)) / max(len(utf8_bytes), 1)`. Xấp xỉ độ phức tạp Kolmogorov / entropy mức byte, bất biến ngôn ngữ cho UTF-8 (VI & EN). |
| `8` | `char_shannon_entropy` | `float32` | `[0.0, 8.0]` | Entropy Shannon ký tự: `-∑ p(c) * log2(p(c))` trên tập ký tự của câu/cửa sổ ngữ cảnh. |
| `9` | `punct_density` | `float32` | `[0.0, 2.0]` | Mật độ dấu câu trên số từ: `count(punct ∈ ",;:—-()\"'?!") / max(W_i, 1)`. |
| `10` | `punct_diversity` | `float32` | `[0.0, 4.0]` | Entropy phân bố các loại dấu câu (hoặc số loại dấu câu chuẩn hóa). AI thường lạm dụng dấu phẩy, hai chấm, gạch ngang dài (`—`) theo khuôn mẫu. |
| `11` | `sent_start_repetition` | `float32` | `[0.0, 1.0]` | Độ lặp cấu trúc đầu câu trên cửa sổ tài liệu: `1 - (|unique(first_2_tokens)| / max(N_sents, 1))`. |
| `12` | `transition_marker_density` | `float32` | `[0.0, 1.0]` | Mật độ từ nối khuôn mẫu theo ngôn ngữ trên 100 từ (chia 100): khớp từ điển `vi_markers.json` (*"tuy nhiên", "hơn nữa", "tóm lại", "có thể thấy rằng", "bên cạnh đó"...*) và `en_markers.json` (*"furthermore", "moreover", "in conclusion", "it is worth noting", "delve into"...*). |
| `13` | `stopword_ratio` | `float32` | `[0.0, 1.0]` | Tỷ lệ từ chức năng/stopwords theo ngôn ngữ (`count(stopwords) / max(W_i, 1)`). |
| `14` | `trigram_repeat_ratio` | `float32` | `[0.0, 1.0]` | Độ lặp cụm 3-gram trong cửa sổ tài liệu: `1 - (|unique_3grams| / max(|all_3grams|, 1))`. |
| `15` | `knn_memory_ai_score` | `float32` | `[0.0, 1.0]` | **Điểm k-NN Vector Memory (có Cold-Start Smoothing):** Tính `s_raw` bằng trung bình trọng số cosine similarity của `k = 7` láng giềng gần nhất trong `feedback_samples` (trên 15 đặc trưng chuẩn hóa `[0..14]`, cùng `schema_version = 1`). Để tránh lệch cực đoan khi mới có 1–2 phản hồi, áp dụng làm mượt Bayesian về giá trị trung tính `0.5`: yêu cầu tối thiểu `min_per_class = 3` mẫu cho mỗi nhãn (`n_human`, `n_ai`), nếu chưa đạt thì kéo mạnh về `0.5` theo công thức `n_eff = min(n_human, n_ai) * 2` và `s_smooth = 0.5 + (n_eff / (n_eff + alpha)) * (s_raw - 0.5)` (với `alpha = 10.0`; khi `n_eff == 0` trả về đúng `0.5`). Khi huấn luyện `trainer.py`, tính bằng Leave-One-Out trên tập train để chống data leakage, tuyệt đối không dùng Golden Set. |

**Ràng buộc dữ liệu Seed Model (`scripts/train_seed_model.py`):**
- Chỉ được phép huấn luyện từ tập mẫu **văn bản thật** (Tiếng Việt + Tiếng Anh, cả Human và AI) đặt trong `backend/tests/fixtures/seed_train_vi_en.json`.
- **Tuyệt đối cấm** sinh dữ liệu random/synthetic giả lập để train seed model.
- Tách biệt 100% với `backend/tests/golden_dataset.json` (Golden Set chỉ dùng để đánh giá, không bao giờ xuất hiện trong `fixtures/`).

**Cơ chế tạo `ai_reasons[]` (Không dùng heuristic giả):**
Từ vector 16 đặc trưng thực tế đã trích xuất, hệ thống so sánh các giá trị vượt ngưỡng phân vị (hoặc đóng góp đặc trưng cục bộ từ cây LightGBM / z-score so với baseline Human/AI của bộ seed) để sinh danh sách lý do cụ thể cho từng câu (ví dụ: `"Mật độ từ nối khuôn mẫu cao (transition_marker_density=0.08)"`, `"Độ biến thiên độ dài câu thấp (doc_burstiness_cv=0.14)"`, `"Tương đồng cao với mẫu AI đã gắn nhãn (knn_memory_ai_score=0.86)"`).

---

## 4. API Contract (JSON Request/Response)

> **Quy tắc bắt buộc:** Mọi endpoint dưới `/api/analyze`, `/api/feedback`, và `/api/ml/*` đều đi qua dependency `ctx: RequestContext = Depends(get_current_context)` trong `backend/core/auth.py` (kiểm tra session token ở chế độ Local và sẵn sàng thay bằng JWT/OAuth ở chế độ Server).

### 4.1. `POST /api/analyze`

Phân tích văn bản thô (JSON) hoặc hỗ trợ endpoint phụ `POST /api/analyze/file` (đọc `.txt`/`.docx`/`.pdf` trong RAM rồi gọi cùng pipeline).

**Request (`application/json`):**
```json
{
  "text": "Trí tuệ nhân tạo đang thay đổi giáo dục. Hơn nữa, nó giúp cá nhân hóa việc học.",
  "language": "auto",
  "check_ai": true,
  "check_plagiarism": true,
  "check_local_corpus": true,
  "check_web": true,
  "exclude_toc": true,
  "exclude_references": true,
  "include_feature_vectors": true
}
```
- `language`: `"auto" | "vi" | "en"` (mặc định `"auto"`).
- `check_local_corpus` (mặc định `true`) & `check_web` (mặc định `true`, tự động `false` nếu `WEB_SEARCH_PROVIDER=disabled` trong `.env`): cho phép chạy kiểm tra đạo văn nội bộ offline độc lập hoặc song song với web check.
- `exclude_toc` (mặc định `true`) & `exclude_references` (mặc định `true`, áp dụng cho cả `POST /api/analyze` và `POST /api/analyze/file`): **không cắt xóa văn bản gốc** trong `text_extract.py`; thay vào đó `section_filter.py` nhận diện span vùng Mục lục / Tài liệu tham khảo để gắn cờ `skipped_reason` trên từng câu tương ứng, bỏ qua chấm điểm AI/đạo văn nhưng giữ nguyên 100% offset `raw_text[start_idx:end_idx] == text`.
- `include_feature_vectors`: mặc định `true` để frontend gửi kèm lại khi người dùng nhấn feedback (giúp backend không bao giờ phải lưu văn bản gốc).

**Response (`200 OK`):**
```json
{
  "analysis_id": "7f3c9b12-8a41-4c22-9f10-3e91a20b5c11",
  "detected_language": "vi",
  "schema_version": 1,
  "model_version": "1.0.0",
  "summary": {
    "overall_ai_prob": 0.742,
    "overall_plagiarism_prob": 0.185,
    "word_count": 17,
    "sentence_count": 2,
    "skipped_sentence_count": 0,
    "web_queries_executed": 1,
    "web_cache_hits": 0,
    "local_corpus_matches": 0,
    "processing_ms": 148
  },
  "sentences": [
    {
      "index": 0,
      "text": "Trí tuệ nhân tạo đang thay đổi giáo dục.",
      "start_idx": 0,
      "end_idx": 40,
      "skipped_reason": null,
      "ai_prob": 0.612,
      "ai_reasons": [
        "Độ biến thiên độ dài câu thấp (doc_burstiness_cv=0.12)",
        "Tỷ lệ nén zlib thấp cho thấy cấu trúc lặp (zlib_compression_ratio=0.58)"
      ],
      "plagiarism_prob": 0.37,
      "matched_source": {
        "source_type": "web",
        "url": "https://example.edu.vn/ai-giao-duc",
        "title": "Ứng dụng AI trong giáo dục hiện đại",
        "domain": "example.edu.vn",
        "similarity": 0.37,
        "matched_snippet": "Trí tuệ nhân tạo đang thay đổi mạnh mẽ ngành giáo dục...",
        "from_cache": false
      },
      "feature_vector": [1.0, 9.0, -0.5, 0.12, 0.11, 0.91, 0.88, 0.58, 4.12, 0.11, 0.0, 0.0, 0.0, 0.22, 0.0, 0.5]
    },
    {
      "index": 1,
      "text": "Hơn nữa, nó giúp cá nhân hóa việc học.",
      "start_idx": 41,
      "end_idx": 79,
      "skipped_reason": null,
      "ai_prob": 0.871,
      "ai_reasons": [
        "Xuất hiện từ nối khuôn mẫu Tiếng Việt ('hơn nữa')",
        "Điểm k-NN Vector Memory nghiêng về AI (knn_memory_ai_score=0.81)"
      ],
      "plagiarism_prob": 0.0,
      "matched_source": null,
      "feature_vector": [1.0, 8.0, 0.5, 0.12, 0.11, 0.91, 0.88, 0.61, 4.05, 0.25, 0.69, 0.0, 0.125, 0.375, 0.0, 0.81]
    }
  ]
}
```
> **Cam kết Offset Integrity & Skipped Sections:** Với mọi phần tử `s` trong `sentences[]` (kể cả câu bị bỏ qua có `skipped_reason: "toc" | "references"`), luôn đảm bảo `raw_text[s.start_idx:s.end_idx] == s.text`. Các câu có `skipped_reason != null` có `ai_prob = null`, `plagiarism_prob = null`, `ai_reasons = []`, `matched_source = null` và không tính vào điểm trung bình tổng quan.

---

### 4.2. `POST /api/feedback`

Người dùng đánh dấu một câu hoặc cả đoạn là `human (0)` hay `ai (1)`. Chỉ lưu `feature_vector` (đã validate đúng 16 số hữu hạn và khớp `SCHEMA_VERSION = 1`), không nhận hay lưu văn bản thô.

**Request:**
```json
{
  "schema_version": 1,
  "language": "vi",
  "scope": "sentence",
  "feature_vector": [1.0, 8.0, 0.5, 0.12, 0.11, 0.91, 0.88, 0.61, 4.05, 0.25, 0.69, 0.0, 0.125, 0.375, 0.0, 0.81],
  "label": 0,
  "predicted_prob": 0.871
}
```

**Response (`201 Created`):**
```json
{
  "status": "saved",
  "sample_uuid": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "total_feedback_count": 42
}
```

---

### 4.3. `POST /api/ml/retrain`

Kích hoạt vòng lặp huấn luyện Challenger mới từ dữ liệu nền + `feedback_samples` (tuyệt đối cách ly `golden_dataset.json`), xuất ra ONNX tạm, đánh giá trên Golden Set và chỉ promote nếu **`new_f1 > current_f1` VÀ `new_fpr <= current_fpr`**.

**Request:**
```json
{
  "min_feedback_samples": 10
}
```

**Response (`200 OK`):**
```json
{
  "promoted": true,
  "reason": "Challenger beat Champion on Golden Set (F1 improved, FPR maintained)",
  "previous_model": {
    "model_version": "1.0.0",
    "golden_f1": 0.842,
    "golden_fpr": 0.065
  },
  "candidate_model": {
    "model_version": "1.0.1-local.20261224",
    "schema_version": 1,
    "golden_f1": 0.869,
    "golden_fpr": 0.058,
    "train_sample_count": 1242
  }
}
```

---

### 4.4. `GET /api/ml/export-feedback` & `POST /api/ml/import-feedback`

Cho phép người dùng sao lưu hoặc chia sẻ dữ liệu vector phản hồi ẩn danh (không chứa văn bản gốc) giữa các máy.

- **`GET /api/ml/export-feedback`** -> Trả về JSON (kèm header `Content-Disposition` khi cần):
```json
{
  "export_format_version": 1,
  "schema_version": 1,
  "exported_at": "2026-12-24T15:10:00Z",
  "count": 2,
  "samples": [
    {
      "sample_uuid": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
      "language": "vi",
      "scope": "sentence",
      "feature_vector": [1.0, 8.0, 0.5, 0.12, 0.11, 0.91, 0.88, 0.61, 4.05, 0.25, 0.69, 0.0, 0.125, 0.375, 0.0, 0.81],
      "label": 0,
      "created_at": "2026-12-24T15:05:00Z"
    }
  ]
}
```

- **`POST /api/ml/import-feedback`** -> Nhận payload cùng cấu trúc trên. Kiểm tra nghiêm ngặt `schema_version == 1`, độ dài vector `== 16`, giá trị hữu hạn (`not NaN/Inf`), và chống trùng lặp theo `sample_uuid`.
```json
{
  "imported": 18,
  "skipped_duplicates": 4,
  "rejected_invalid": 0
}
```

---

### 4.5. `POST /api/ml/check-update`

Kiểm tra manifest từ xa (`MODEL_UPDATE_URL` trong `.env`, ví dụ GitHub Releases / CDN JSON). Chỉ tải `model_active.onnx` mới khi:
1. `remote.schema_version == local.SCHEMA_VERSION` (hiện tại `1`),
2. `remote.model_version > local.model_version` (so sánh SemVer),
3. Khớp checksum `sha256` sau khi tải về file tạm, rồi mới atomic-replace `model_active.onnx` và hot-reload `InferenceSession`.

**Request:**
```json
{
  "apply_if_available": true
}
```

**Response (`200 OK`):**
```json
{
  "update_available": true,
  "applied": true,
  "status": "updated",
  "local_schema_version": 1,
  "remote_schema_version": 1,
  "previous_version": "1.0.0",
  "current_version": "1.1.0",
  "message": "Đã cập nhật model_active.onnx phiên bản 1.1.0 thành công."
}
```
*(Nếu lệch `schema_version`, trả về `applied: false`, `status: "schema_mismatch"`, tuyệt đối không tải file `.onnx`.)*

---

### 4.6. Đạo văn Nội bộ (Local Corpus), Web Search Adapter, Sampling & Cache theo Hash

Hệ thống đạo văn (`backend/engines/plagiarism.py`) gồm **2 nguồn kiểm tra độc lập/song song** và luôn bỏ qua các câu có `skipped_reason != null`:

#### A. Local Corpus Plagiarism (`backend/engines/local_corpus.py` — 100% Offline)
- Quét các tài liệu tham chiếu đặt sẵn trong `storage/corpus/` (`.txt`, `.docx`, `.pdf`), xây dựng chỉ mục **TF-IDF character/word n-gram** bằng `scikit-learn` (tự động re-index trong RAM khi phát hiện file thay đổi theo `mtime`).
- Nếu `ENABLE_EMBEDDINGS=true`, kết hợp thêm điểm cosine similarity từ embedding để phát hiện diễn giải lại (paraphrase).
- Trả về `matched_source` với `source_type: "local_corpus"` và tên file nguồn (`domain: "local_corpus"`, `url: null`). Giúp ứng dụng hoạt động và chạy test đầy đủ ngay cả khi hoàn toàn offline hoặc tắt web check.

#### B. Web Search Provider Adapter (`backend/engines/web_search.py` — Không cào HTML trực tiếp)
- **Tuyệt đối không tự cào HTML trực tiếp từ Google/Bing** để tránh CAPTCHA và lỗi đổi DOM.
- Thiết kế theo giao diện `WebSearchProvider` cấu hình qua biến môi trường `WEB_SEARCH_PROVIDER`:
  - `ddgs` (**mặc định**): dùng thư viện `ddgs` miễn phí, không cần API key.
  - `serper`: gọi Serper API khi có `SERPER_API_KEY` trong `.env`.
  - `tavily`: gọi Tavily Search API khi có `TAVILY_API_KEY` trong `.env`.
  - `disabled`: tắt hẳn web check (chỉ chạy Local Corpus và AI Detection).

#### C. Chiến lược Sampling khi Check Web & Cơ chế Cache theo Hash
Để tránh bị chặn rate-limit, giữ thời gian phản hồi nhanh và tiết kiệm băng thông:

1. **Chuẩn hóa & Hash câu (No-Repository Cache Key):**
   - Chuẩn hóa Unicode NFC -> chuyển chữ thường -> bỏ dấu câu biên -> gom nhiều khoảng trắng thành 1.
   - Tính `sentence_hash = sha256(normalized_sentence.encode("utf-8")).hexdigest()`.
   - Tra bảng `web_cache` trước: nếu tồn tại bản ghi có `expires_at > now(UTC)`, sử dụng kết quả cache ngay (`from_cache: true`), không tốn quota truy vấn web.
2. **Chiến lược Sampling thông minh (Tối đa 8 câu / 1.000 từ):**
   - **Ngưỡng động:** `max_queries = min(MAX_WEB_QUERIES_HARD_CAP, max(3, ceil((word_count / 1000) * 8)))`, với `MAX_WEB_QUERIES_HARD_CAP = 20` mỗi lần phân tích (cấu hình được qua `.env`).
   - **Lọc bỏ ứng viên kém chất lượng:** Bỏ qua câu có `skipped_reason != null` (Mục lục/Tài liệu tham khảo), câu quá ngắn (`< 8` từ), câu chỉ gồm số liệu/trích dẫn URL, hoặc câu đã có trong `web_cache`.
   - **Chấm điểm ưu tiên chọn câu (Information-Dense Stratified Sampling):**
     - Chia văn bản thành các phân đoạn đều nhau (đầu, giữa, cuối) để phủ đều toàn bài.
     - Trong mỗi phân đoạn, ưu tiên câu có **mật độ từ thực cao** (tỷ lệ non-stopword cao, độ dài 12–35 từ, nhiều từ khóa/danh từ riêng).
   - **Giới hạn đồng thời & An toàn mạng:** Chạy tối đa 3 request đồng thời (`asyncio.Semaphore(3)`), timeout 6 giây/request, jitter delay nhẹ giữa các batch. Nếu provider lỗi/timeout, trả về cảnh báo mềm mà không làm hỏng phần chấm điểm AI hay Local Corpus.
3. **Tính `plagiarism_prob` thực (No Mock Scores):**
   - Với các snippet trả về, tính độ tương đồng tổ hợp từ **Character/Word n-gram Jaccard + Longest Common Substring ratio** (và cộng thêm Cosine Similarity từ embedding nếu `ENABLE_EMBEDDINGS=true`), rồi chọn mức cao nhất giữa Local Corpus và Web match.
   - Lưu kết quả web vào `web_cache` theo `sentence_hash` với TTL **7 ngày** nếu có match (`has_match=True`), và **24 giờ** nếu không có match (`has_match=False`) để tránh lặp lại truy vấn vô ích.

---

## 5. Chiến lược Portable & Đóng gói (`PyInstaller --onedir`)

### 5.1. Phân giải đường dẫn động trong `backend/core/config.py`

Tách bạch rõ **2 gốc đường dẫn** để ứng dụng chạy mượt cả trong môi trường Dev lẫn khi đóng gói bằng `PyInstaller --onedir` (kể cả khi người dùng giải nén sang thư mục bất kỳ hoặc chạy từ USB):

```text
is_frozen = getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")
```

| Loại đường dẫn | Môi trường Dev (`python`) | Môi trường Frozen (`PyInstaller --onedir`) | Quyền & Mục đích |
| :--- | :--- | :--- | :--- |
| `BUNDLE_DIR` | Thư mục gốc repo (`Path(__file__).resolve().parents[2]`) | `Path(sys._MEIPASS)` | **Read-only:** Chứa `frontend/dist`, `backend/engines/lexicons/`, `backend/ml/seed_model/` |
| `STORAGE_DIR` | `<repo>/storage` (hoặc biến môi trường `STORAGE_DIR`) | `Path(sys.executable).resolve().parent / "storage"` (hoặc `STORAGE_DIR`) | **Read-Write:** Chứa `db/app.sqlite3`, `corpus/`, `models/model_active.onnx`, `models/version.json`, `logs/` |
| `FRONTEND_DIST_DIR` | `BUNDLE_DIR / "frontend" / "dist"` | `BUNDLE_DIR / "frontend" / "dist"` | File tĩnh React/Vite build production |
| `DATABASE_URL` | Lấy từ `.env`, mặc định `sqlite:///{STORAGE_DIR}/db/app.sqlite3` | Tương tự (tự tạo thư mục `storage/db` nếu chưa có) | Hỗ trợ chuyển sang PostgreSQL trên Server |

**Cơ chế First-Run Bootstrap:**
Khi khởi động, `config.py` / `lifespan` tự động tạo các thư mục con trong `STORAGE_DIR`. Nếu `STORAGE_DIR/models/model_active.onnx` chưa tồn tại, hệ thống tự động sao chép `model_seed.onnx` và `version.json` từ `BUNDLE_DIR/backend/ml/seed_model/` sang `STORAGE_DIR/models/` để người dùng có thể chấm điểm ngay lập tức và vẫn cập nhật/retrain được về sau.

---

### 5.2. Phục vụ `frontend/dist`, tìm cổng trống, Session Token & Thoát sạch

1. **Phục vụ tĩnh `frontend/dist` trực tiếp từ FastAPI:**
   - Mount thư mục tĩnh `/assets` -> `FRONTEND_DIST_DIR / "assets"`.
   - Route SPA fallback `GET /{full_path:path}`: nếu path không bắt đầu bằng `api/`, kiểm tra tệp tĩnh tương ứng (như `favicon.ico`), nếu không có thì trả về `FRONTEND_DIST_DIR / "index.html"`.
   - Trong chế độ Dev (`Vite dev server`), cấu hình CORS giới hạn chặt ở `http://localhost:5173` và `http://127.0.0.1:5173`. Trong chế độ Production/Portable, không mở wildcard CORS (`*`).

2. **Tự động tìm cổng trống trên `127.0.0.1`:**
   - Luôn bind duy nhất trên loopback `127.0.0.1` (tuyệt đối không mở `0.0.0.0` ở chế độ Local desktop để tránh lộ mạng LAN).
   - `launcher.py` thử bind cổng ưu tiên (mặc định `8765`); nếu bận, gọi `sock.bind(("127.0.0.1", 0))` để hệ điều hành cấp một cổng trống ngẫu nhiên, sau đó truyền cổng này cho `uvicorn.Server`.

3. **Bảo vệ bằng Session Token (`backend/core/auth.py`):**
   - Mỗi lần khởi động chế độ Local, `launcher.py` sinh `SESSION_TOKEN = secrets.token_urlsafe(32)` trong RAM.
   - Trình duyệt được mở tự động tại URL `http://127.0.0.1:<port>/?token=<SESSION_TOKEN>`.
   - Frontend ngay lập tức gọi `POST /api/auth/session` với token đó -> Backend xác thực và cấp cookie `HttpOnly; SameSite=Strict; Path=/` (đồng thời Frontend xóa `?token=...` khỏi thanh địa chỉ bằng `window.history.replaceState` và cũng hỗ trợ gửi header `X-Session-Token`).
   - Mọi request tới `/api/*` (trừ `/api/health` và `/api/auth/session`) đều bị từ chối `401 Unauthorized` nếu thiếu/sai token, ngăn chặn các trang web khác trên trình duyệt gọi lén localhost (CSRF/DNS rebinding).

4. **Thoát tiến trình sạch sẽ (Clean Shutdown):**
   - Cung cấp nút **"Thoát ứng dụng"** trên giao diện gọi `POST /api/system/shutdown` (được bảo vệ bởi `SESSION_TOKEN`).
   - Endpoint này đặt cờ `server.should_exit = True` để Uvicorn hoàn tất các request đang dở, chạy FastAPI `lifespan` teardown (đóng pool SQLAlchemy, giải phóng `InferenceSession`, flush log) rồi thoát với mã `0`.
   - Đăng ký đồng thời signal handlers (`SIGINT`, `SIGTERM`, `SIGBREAK` trên Windows) để đóng sạch khi người dùng tắt cửa sổ console hoặc nhấn `Ctrl+C`, đảm bảo không để lại tiến trình Python/uvicorn treo ngầm.
