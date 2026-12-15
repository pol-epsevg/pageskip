from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from src.config import ElasticsearchConfig
from src.es.schema import build_ticket_index_mapping


class TicketElasticsearchClient:
    def __init__(self, config: ElasticsearchConfig):
        self.config = config
        self.client = Elasticsearch(config.url)

    def ping(self) -> bool:
        return bool(self.client.ping())

    def close(self) -> None:
        self.client.close()

    def ensure_index(self) -> None:
        if self.client.indices.exists(index=self.config.index_name):
            return
        mapping = build_ticket_index_mapping(self.config.embedding_dims)
        self.client.indices.create(index=self.config.index_name, body=mapping)

    def fetch_known_urls(self) -> set[str]:
        if not self.client.indices.exists(index=self.config.index_name):
            return set()

        resp = self.client.search(
            index=self.config.index_name,
            body={"_source": ["url"], "query": {"match_all": {}}},
            size=10000,
        )
        return {
            hit["_source"]["url"]
            for hit in resp["hits"]["hits"]
            if "url" in hit["_source"]
        }

    def fetch_existing_hashes(self) -> dict[str, str]:
        if not self.client.indices.exists(index=self.config.index_name):
            return {}

        existing: dict[str, str] = {}
        resp = self.client.search(
            index=self.config.index_name,
            body={"_source": ["content_hash"], "query": {"match_all": {}}},
            scroll=self.config.scroll_timeout,
            size=self.config.scroll_size,
        )
        scroll_id = resp.get("_scroll_id")
        hits = resp["hits"]["hits"]

        while hits:
            for hit in hits:
                content_hash = hit.get("_source", {}).get("content_hash")
                if content_hash:
                    existing[hit["_id"]] = content_hash
            resp = self.client.scroll(
                scroll_id=scroll_id, scroll=self.config.scroll_timeout
            )
            scroll_id = resp.get("_scroll_id")
            hits = resp["hits"]["hits"]

        if scroll_id:
            self.client.clear_scroll(scroll_id=scroll_id)

        return existing

    def bulk_index(self, actions: list[dict]) -> None:
        if actions:
            bulk(self.client, actions)

    def msearch(self, searches: list[dict]) -> dict:
        return self.client.msearch(searches=searches)
