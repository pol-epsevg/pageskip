from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from scrapy.exceptions import DropItem

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk


class EmbeddingPipeline:
    def open_spider(self, spider):
        self.model = SentenceTransformer(
            "microsoft/harrier-oss-v1-0.6b",
            model_kwargs={"torch_dtype": "bfloat16"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def process_item(self, item, spider):
        raw_text = (item.get("text") or "").strip()
        subject = (item.get("subject") or "").strip()

        if not raw_text and not subject:
            raise DropItem(f"Empty text for ticket {item.get('number')}")

        body_chunks = self.splitter.split_text(raw_text) if raw_text else []

        if not body_chunks:
            body_chunks = [subject]

        chunks = []
        for chunk in body_chunks:
            chunk = chunk.strip()
            if len(body_chunks) > 1 and len(chunk) < 80:
                continue
            contextualized = f"Assumpte: {subject}\n{chunk}" if subject else chunk
            chunks.append(contextualized)

        embeddings = self.model.encode(chunks, normalize_embeddings=True)

        item["chunks"] = [
            {
                "id": f"{item['number']}_{i}",
                "chunk_index": i,
                "text": text,
                "embedding": vector.tolist(),
            }
            for i, (text, vector) in enumerate(zip(chunks, embeddings))
        ]
        return item


class ElasticsearchPipeline:
    def __init__(self, es_url, index_name):
        self.es_url = es_url
        self.index_name = index_name
        self.buffer = []

    @classmethod
    def from_crawler(cls, crawler):
        return cls(
            es_url=crawler.settings.get("ELASTICSEARCH_URL", "http://localhost:9200"),
            index_name=crawler.settings.get("ELASTICSEARCH_INDEX", "tickets"),
        )

    def open_spider(self, spider):
        self.es = Elasticsearch(self.es_url)
        self._ensure_index()

    def _ensure_index(self):
        if self.es.indices.exists(index=self.index_name):
            return

        mapping = {
            "settings": {
                "analysis": {
                    "filter": {
                        "catalan_elision": {
                            "type": "elision",
                            "articles": ["d", "l", "m", "n", "s", "t"],
                            "articles_case": True,
                        },
                        "catalan_stop": {
                            "type": "stop",
                            "stopwords": "_catalan_",
                        },
                        "catalan_stemmer": {
                            "type": "stemmer",
                            "language": "catalan",
                        },
                        "spanish_stop": {
                            "type": "stop",
                            "stopwords": "_spanish_",
                        },
                        "spanish_stemmer": {
                            "type": "stemmer",
                            "language": "spanish",
                        },
                    },
                    "analyzer": {
                        "ca_folded": {
                            "tokenizer": "standard",
                            "filter": [
                                "catalan_elision",
                                "lowercase",
                                "asciifolding",
                                "catalan_stop",
                                "catalan_stemmer",
                            ],
                        },
                        "es_folded": {
                            "tokenizer": "standard",
                            "filter": [
                                "lowercase",
                                "asciifolding",
                                "spanish_stop",
                                "spanish_stemmer",
                            ],
                        },
                    },
                }
            },
            "mappings": {
                "properties": {
                    "url": {"type": "keyword"},
                    "number": {"type": "keyword"},
                    "subject": {
                        "type": "text",
                        "fields": {
                            "ca": {"type": "text", "analyzer": "ca_folded"},
                            "es": {"type": "text", "analyzer": "es_folded"},
                            "keyword": {"type": "keyword"},
                        },
                    },
                    "creation_date": {"type": "date"},
                    "text": {
                        "type": "text",
                        "fields": {
                            "ca": {"type": "text", "analyzer": "ca_folded"},
                            "es": {"type": "text", "analyzer": "es_folded"},
                        },
                    },
                    "chunks": {
                        "type": "nested",
                        "properties": {
                            "id": {"type": "keyword"},
                            "chunk_index": {"type": "integer"},
                            "text": {"type": "text"},
                            "embedding": {
                                "type": "dense_vector",
                                "dims": 1024,
                                "index": True,
                                "similarity": "cosine",
                            },
                        },
                    },
                }
            },
        }

        self.es.indices.create(index=self.index_name, body=mapping)

    def process_item(self, item, spider):
        doc_id = item.get("number") or item.get("url")
        self.buffer.append(
            {
                "_index": self.index_name,
                "_id": doc_id,
                "_source": dict(item),
            }
        )

        if len(self.buffer) >= 16:
            self._flush()

        return item

    def close_spider(self, spider):
        self._flush()
        self.es.close()

    def _flush(self):
        if not self.buffer:
            return
        bulk(self.es, self.buffer)
        self.buffer.clear()
