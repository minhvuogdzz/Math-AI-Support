from langchain_core.language_models import LLM
from typing import Any, List, Optional
from transformers import pipeline

class Qwen2_5_LLM(LLM):
    model: Any = None
    tokenizer: Any = None

    def __init__(self, model, tokenizer, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.tokenizer = tokenizer

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        messages = [{"role": "user", "content": prompt}]
        pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=600,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.2,
            pad_token_id=self.tokenizer.eos_token_id,
            trust_remote_code=True
        )
        response = pipe(messages)
        # Xử lý output theo định dạng Qwen chat
        return response[0]["generated_text"][-1]["content"]

    @property
    def _llm_type(self) -> str:
        return "qwen2.5"