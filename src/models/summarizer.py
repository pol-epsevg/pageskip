import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import PromptsConfig, SummaryModelConfig


class TicketSummarizer:
    def __init__(self, config: SummaryModelConfig, prompts: PromptsConfig):
        self.config = config
        self.prompts = prompts
        self.tokenizer = AutoTokenizer.from_pretrained(config.name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.name,
            torch_dtype=getattr(torch, config.torch_dtype),
            device_map=config.device_map,
        )

    def summarize(self, subject: str, content: str) -> str:
        clean_subject = subject.strip()
        clean_content = content.strip()[: self.config.max_content_chars]

        if not clean_content and not clean_subject:
            return "No ticket description available."

        user_prompt = self.prompts.summary_user.format(
            subject=clean_subject,
            content=clean_content,
        )

        messages = [
            {"role": "system", "content": self.prompts.summary_system},
            {"role": "user", "content": user_prompt},
        ]

        try:
            text_input = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text_input = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self.tokenizer([text_input], return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        output_ids = generated_ids[0][inputs.input_ids.shape[1] :]
        raw_summary = self.tokenizer.decode(output_ids, skip_special_tokens=True)

        # Strip <think>...</think> blocks if a model still produces them
        summary = re.sub(
            r"<think>.*?(?:</think>|$)", "", raw_summary, flags=re.DOTALL
        ).strip()

        return " ".join(summary.split())
