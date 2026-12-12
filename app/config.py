from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_mode: str = "fake"
    gen_model: str = "openai/gpt-6-luna"
    judge_model: str = "anthropic/claude-haiku-5.5"
    # gpt-6-luna is a reasoning model: hidden reasoning tokens count against max_tokens and cost money.
    # "low" gave 0 reasoning tokens, a cleaner answer and ~4x lower cost in testing. "" = don't send it.
    gen_reasoning_effort: str = "low"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    collection: str = "heading"          # "fixed" | "heading"
    search_mode: str = "hybrid"          # "vector" | "hybrid"
    use_rerank: bool = True
    # Everyday wording -> medical terms (app/rewrite.py): "always" searches both wordings, "fallback" retries
    # only a search the gate would refuse, "off" never rewrites.
    rewrite_mode: str = "always"
    gate_threshold: float = 0.65         # tuned on the dev split: python -m evals.run --tune-gate
    top_k_candidates: int = 20
    top_n: int = 5

    max_question_chars: int = 500
    max_answer_tokens: int = 400
    frontend_origin: str = "http://localhost:3000"


settings = Settings()
