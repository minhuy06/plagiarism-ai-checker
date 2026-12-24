# Project Rules: Local Plagiarism & AI Checker (VI/EN)

## Architecture & Portability
- Backend: Python 3.11+, FastAPI, SQLAlchemy (SQLite via DATABASE_URL), Pydantic v2, scikit-learn / LightGBM, onnxruntime, skl2onnx.
- Frontend: React + Vite + Tailwind CSS. Production mode must be served directly by FastAPI from `frontend/dist`.
- Path Safety: All runtime paths (`storage/`, `frontend/dist`) must resolve via `backend/core/config.py` supporting both normal Python and PyInstaller frozen (`sys._MEIPASS`) execution.
- Server-Ready Boundary: Every analysis and feedback endpoint must depend on `get_current_context` in `backend/core/auth.py` (currently returns local default user).

## Strict Engine Rules
- NO MOCK SCORES: Never use random numbers or fake heuristics. Scores must come from real extracted features, ONNX inference, or similarity calculations.
- OFFSET INTEGRITY: Bilingual (VI/EN) sentence splitters must return exact character spans `(start_idx, end_idx)` matching `raw_text[start_idx:end_idx]`.
- NO REPOSITORY: Never store raw user documents in SQLite. Only persist numeric feature vectors and labels when the user explicitly submits feedback.
- LIGHTWEIGHT STARTUP: Optional heavy models (embeddings/perplexity) must be gated behind `.env` flags with automatic fallback to lightweight statistical features.

## Adaptive ML & Model-Only Update Rules
- Fixed Schema: `backend/ml/features.py` defines `SCHEMA_VERSION = 1` and fixed feature ordering.
- Golden Set Isolation: Never include `backend/tests/golden_dataset.json` in training data.
- Champion vs Challenger: `trainer.py` only promotes a new `.onnx` model and updates `version.json` if `new_f1 > current_f1` and `new_fpr <= current_fpr`.
- Safe Remote Update: `updater.py` only downloads remote `model_active.onnx` when remote `schema_version` matches local `SCHEMA_VERSION` and remote `model_version` is newer.

## Verification Gate
- Run `pytest` after any change in `backend/engines/` or `backend/ml/` before reporting completion.