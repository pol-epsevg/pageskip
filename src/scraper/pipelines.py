import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter
from scrapy.exceptions import DropItem

from src.config import get_config
from src.elasticsearch.client import TicketElasticsearchClient
from src.models.embedder import TextEmbedder


def compute_content_hash(item: dict) -> str:
    subject = (item.get("subject") or "").strip()
    solicitant = (item.get("solicitant") or "").strip()
    text = (item.get("text") or "").strip()
    payload = f"{subject}\n---\n{solicitant}\n---\n{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class SkipUnchangedPipeline:
    def __init__(self):
        self.cfg = get_config()
        self.es: TicketElasticsearchClient | None = None
        self.existing_hashes: dict[str, str] = {}

    def open_spider(self, spider):
        self.es = TicketElasticsearchClient(self.cfg.elasticsearch)
        self.existing_hashes = self.es.fetch_existing_hashes()
        spider.logger.info(
            f"Loaded {len(self.existing_hashes)} existing ticket hashes from Elasticsearch."
        )

    def process_item(self, item, spider):
        doc_id = str(item.get("number") or item.get("url"))
        new_hash = compute_content_hash(item)
        item["content_hash"] = new_hash

        if self.existing_hashes.get(doc_id) == new_hash:
            raise DropItem(f"Unchanged ticket {doc_id}, skipping embedding & indexing.")

        return item

    def close_spider(self, spider):
        if self.es:
            self.es.close()


class EmbeddingPipeline:
    def __init__(self):
        self.cfg = get_config()
        self.embedder: TextEmbedder | None = None
        self.splitter: RecursiveCharacterTextSplitter | None = None

    def open_spider(self, spider):
        self.embedder = TextEmbedder(
            self.cfg.embedding_model,
            self.cfg.prompts.query_instruction,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.cfg.chunking.chunk_size,
            chunk_overlap=self.cfg.chunking.chunk_overlap,
            separators=self.cfg.chunking.separators,
        )

    def process_item(self, item, spider):
        raw_text = (item.get("text") or "").strip()
        subject = (item.get("subject") or "").strip()
        solicitant = (item.get("solicitant") or "").strip()

        if not raw_text and not subject:
            raise DropItem(f"Empty text for ticket {item.get('number')}")

        body_chunks = self.splitter.split_text(raw_text) if raw_text else [subject]

        header_lines = []
        if subject:
            header_lines.append(f"Assumpte: {subject}")
        if solicitant:
            header_lines.append(f"Sol·licitant: {solicitant}")
        header_prefix = "\n".join(header_lines)

        chunks = []
        for chunk in body_chunks:
            chunk = chunk.strip()
            if len(body_chunks) > 1 and len(chunk) < self.cfg.chunking.min_chunk_length:
                continue
            contextualized = f"{header_prefix}\n{chunk}" if header_prefix else chunk
            chunks.append(contextualized)

        embeddings = self.embedder.embed_documents(chunks)

        item["chunks"] = [
            {
                "id": f"{item['number']}_{i}",
                "chunk_index": i,
                "text": text,
                "embedding": vector,
            }
            for i, (text, vector) in enumerate(zip(chunks, embeddings))
        ]
        return item


class ElasticsearchPipeline:
    def __init__(self):
        self.cfg = get_config()
        self.es: TicketElasticsearchClient | None = None
        self.buffer: list[dict] = []

    def open_spider(self, spider):
        self.es = TicketElasticsearchClient(self.cfg.elasticsearch)
        self.es.ensure_index()

    def process_item(self, item, spider):
        doc_id = str(item.get("number") or item.get("url"))
        self.buffer.append(
            {
                "_index": self.cfg.elasticsearch.index_name,
                "_id": doc_id,
                "_source": dict(item),
            }
        )

        if len(self.buffer) >= self.cfg.elasticsearch.bulk_size:
            self._flush()

        return item

    def close_spider(self, spider):
        self._flush()
        if self.es:
            self.es.close()

    def _flush(self):
        if self.es and self.buffer:
            self.es.bulk_index(self.buffer)
            self.buffer.clear()
