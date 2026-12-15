from src.config import get_config

_cfg = get_config()

BOT_NAME = "pageskip"

SPIDER_MODULES = ["src.scraper.spiders"]
NEWSPIDER_MODULE = "src.scraper.spiders"

USER_AGENT = _cfg.scraper.user_agent
COOKIES_ENABLED = True
ROBOTSTXT_OBEY = False

CONCURRENT_REQUESTS_PER_DOMAIN = _cfg.scraper.concurrent_requests_per_domain
AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = _cfg.scraper.autothrottle_start_delay
AUTOTHROTTLE_MAX_DELAY = _cfg.scraper.autothrottle_max_delay
AUTOTHROTTLE_TARGET_CONCURRENCY = _cfg.scraper.autothrottle_target_concurrency

HTTPCACHE_ENABLED = False
LOG_LEVEL = _cfg.scraper.log_level

ITEM_PIPELINES = {
    "src.scraper.pipelines.SkipUnchangedPipeline": 200,
    "src.scraper.pipelines.EmbeddingPipeline": 300,
    "src.scraper.pipelines.ElasticsearchPipeline": 400,
}
