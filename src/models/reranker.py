from sentence_transformers import CrossEncoder

from src.config import RerankerModelConfig


class TicketReranker:
    def __init__(self, config: RerankerModelConfig):
        self.batch_size = config.batch_size
        self.model = CrossEncoder(
            config.name,
            max_length=config.max_length,
            model_kwargs={"torch_dtype": config.torch_dtype},
        )

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = self.model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]
