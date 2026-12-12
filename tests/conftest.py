"""Tests never spend money: force fake mode before anything reads .env (load_dotenv won't override it)."""
import os

os.environ["LLM_MODE"] = "fake"
