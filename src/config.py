from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class ElasticsearchConfig:
    url: str
    index_name: str
    bulk_size: int
    scroll_timeout: str
    scroll_size: int
    embedding_dims: int


@dataclass(frozen=True)
class ScraperConfig:
    allowed_domains: list[str]
    login_url: str
    ticket_website_url: str
    start_url: str
    request_payload: str
    headless: bool
    user_agent: str
    concurrent_requests_per_domain: int
    autothrottle_start_delay: int
    autothrottle_max_delay: int
    autothrottle_target_concurrency: float
    log_level: str


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int
    chunk_overlap: int
    min_chunk_length: int
    separators: list[str]


@dataclass(frozen=True)
class EmbeddingModelConfig:
    name: str
    torch_dtype: str


@dataclass(frozen=True)
class RerankerModelConfig:
    name: str
    max_length: int
    torch_dtype: str
    batch_size: int


@dataclass(frozen=True)
class SummaryModelConfig:
    name: str
    torch_dtype: str
    device_map: str
    max_new_tokens: int
    max_content_chars: int


@dataclass(frozen=True)
class SearchConfig:
    top_k: int
    rerank_candidates: int
    candidate_pool: int
    rrf_k: int
    lexical_weight: float
    dense_weight: float
    max_rerank_body_chars: int


@dataclass(frozen=True)
class PromptsConfig:
    query_instruction: str
    summary_system: str
    summary_user: str


@dataclass(frozen=True)
class AppConfig:
    elasticsearch: ElasticsearchConfig
    scraper: ScraperConfig
    chunking: ChunkingConfig
    embedding_model: EmbeddingModelConfig
    reranker_model: RerankerModelConfig
    summary_model: SummaryModelConfig
    search: SearchConfig
    prompts: PromptsConfig


def _find_config_path() -> Path:
    env_path = os.getenv("PAGESKIP_CONFIG")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "config.toml"


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    config_path = _find_config_path()
    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    models = raw["models"]
    prompts = raw["prompts"]

    return AppConfig(
        elasticsearch=ElasticsearchConfig(**raw["elasticsearch"]),
        scraper=ScraperConfig(**raw["scraper"]),
        chunking=ChunkingConfig(**raw["chunking"]),
        embedding_model=EmbeddingModelConfig(**models["embedding"]),
        reranker_model=RerankerModelConfig(**models["reranker"]),
        summary_model=SummaryModelConfig(**models["summary"]),
        search=SearchConfig(**raw["search"]),
        prompts=PromptsConfig(
            query_instruction=prompts["query_instruction"].strip(),
            summary_system=prompts["summary_system"].strip(),
            summary_user=prompts["summary_user"].strip(),
        ),
    )
