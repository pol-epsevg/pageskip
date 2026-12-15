from sentence_transformers import SentenceTransformer

from src.config import EmbeddingModelConfig


class TextEmbedder:
    def __init__(self, config: EmbeddingModelConfig, query_instruction: str):
        self.query_instruction = query_instruction
        self.model = SentenceTransformer(
            config.name,
            model_kwargs={"torch_dtype": config.torch_dtype},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        instructed = self.query_instruction.format(query=query.strip())
        vec = self.model.encode(instructed, normalize_embeddings=True)
        return vec.tolist()
