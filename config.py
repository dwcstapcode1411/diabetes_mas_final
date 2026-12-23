"""Quản lý cấu hình cục bộ cho dự án diabetes_mas_final (Project v2)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent

# Tải biến môi trường từ tệp .env nếu tồn tại
load_dotenv(BASE_DIR / ".env")


def resolve_path(path_value: str | Path) -> Path:
    """Chuyển đường dẫn tương đối thành đường dẫn tuyệt đối theo thư mục gốc dự án."""
    path = Path(path_value)
    return path if path.is_absolute() else (BASE_DIR / path)


DATA_PATH: str = os.getenv("DATA_PATH", "data/diabetes_dataset.csv")
MODEL_PATH: str = os.getenv("MODEL_PATH", "models/mlp_calibrated.joblib")
MODEL_META_PATH: str = os.getenv("MODEL_META_PATH", "models/model_meta.json")
MODEL_COMPARISON_PATH: str = os.getenv(
    "MODEL_COMPARISON_PATH", "models/model_comparison.json"
)
MAS_BENCHMARK_PATH: str = os.getenv(
    "MAS_BENCHMARK_PATH", "models/mas_benchmark.json"
)
ABLATION_RESULTS_PATH: str = os.getenv(
    "ABLATION_RESULTS_PATH", "models/ablation_results.json"
)

NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER: str = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or "neo4j"
NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "12345678")
NEO4J_DATABASE: str = os.getenv("NEO4J_DATABASE", "neo4j")

# Tùy chọn LLM + Citation Critic Mode (mặc định tắt nếu không cấu hình key)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

KB_DIR: Path = BASE_DIR / "kb"
MODELS_DIR: Path = BASE_DIR / "models"
TESTS_DIR: Path = BASE_DIR / "tests"
TEMPLATES_DIR: Path = BASE_DIR / "templates"
LOGS_DIR: Path = BASE_DIR / "logs"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2


class Config:
    """Lớp gom cấu hình phục vụ import hướng đối tượng hoặc Flask."""

    BASE_DIR = BASE_DIR
    DATA_PATH = DATA_PATH
    MODEL_PATH = MODEL_PATH
    MODEL_META_PATH = MODEL_META_PATH
    MODEL_COMPARISON_PATH = MODEL_COMPARISON_PATH
    MAS_BENCHMARK_PATH = MAS_BENCHMARK_PATH
    ABLATION_RESULTS_PATH = ABLATION_RESULTS_PATH
    NEO4J_URI = NEO4J_URI
    NEO4J_USER = NEO4J_USER
    NEO4J_PASSWORD = NEO4J_PASSWORD
    NEO4J_DATABASE = NEO4J_DATABASE
    GEMINI_API_KEY = GEMINI_API_KEY
    GEMINI_MODEL = GEMINI_MODEL
    KB_DIR = KB_DIR
    MODELS_DIR = MODELS_DIR
    TESTS_DIR = TESTS_DIR
    TEMPLATES_DIR = TEMPLATES_DIR
    LOGS_DIR = LOGS_DIR
    RANDOM_STATE = RANDOM_STATE
    TEST_SIZE = TEST_SIZE
