"""Text generation backends behind one interface: vLLM or HF transformers.

Prompts are rendered with the model's own chat template and passed as token
ids, so both backends see exactly the same input (no double BOS).
A backend is described by a spec string ``kind:dtype:gpus``, e.g.
``vllm:float32:2`` (tensor parallel over 2 GPUs) or ``hf:float16:1``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

from hw4.config import MAX_MODEL_LEN, SEED

log = logging.getLogger(__name__)

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class BackendSpec:
    kind: str
    dtype: str
    gpus: int = 1

    @classmethod
    def parse(cls, text: str) -> "BackendSpec":
        kind, dtype, gpus = text.split(":")
        if kind not in ("vllm", "hf"):
            raise ValueError(f"unknown backend kind: {kind}")
        return cls(kind, dtype, int(gpus))

    def __str__(self) -> str:
        return f"{self.kind}:{self.dtype}:{self.gpus}"


@dataclass(frozen=True)
class GenParams:
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    n: int = 1


class Backend(Protocol):
    tokenizer: Any

    def generate(self, prompts: list[list[int]], params: GenParams) -> list[list[str]]:
        """``n`` completions for every prompt, in prompt order."""
        ...


def encode_chat(tokenizer: Any, messages: Messages, **template_kwargs: Any) -> list[int]:
    """Token ids of a chat prompt that ends with the assistant turn header."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def is_multimodal(model: str) -> bool:
    from transformers import AutoConfig

    return hasattr(AutoConfig.from_pretrained(model), "vision_config")


class VLLMBackend:
    def __init__(self, model: str, spec: BackendSpec, max_model_len: int = MAX_MODEL_LEN, chunk: int = 1024):
        from vllm import LLM

        kwargs: dict[str, Any] = {
            "model": model,
            "dtype": spec.dtype,
            "tensor_parallel_size": spec.gpus,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": 0.88,
            "seed": SEED,
        }
        if is_multimodal(model):
            kwargs["limit_mm_per_prompt"] = {"image": 0}
        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.chunk = chunk

    def generate(self, prompts: list[list[int]], params: GenParams) -> list[list[str]]:
        from vllm import SamplingParams

        sampling = SamplingParams(
            n=params.n, temperature=params.temperature, top_p=params.top_p,
            max_tokens=params.max_new_tokens, seed=SEED if params.temperature > 0 else None,
        )
        results: list[list[str]] = []
        start = time.monotonic()
        for i in range(0, len(prompts), self.chunk):
            batch = [{"prompt_token_ids": ids} for ids in prompts[i : i + self.chunk]]
            outputs = self.llm.generate(batch, sampling, use_tqdm=False)
            results.extend([o.text for o in out.outputs] for out in outputs)
            log.info("vllm: %d/%d prompts, %.0fs", len(results), len(prompts), time.monotonic() - start)
        return results


class HFBackend:
    def __init__(self, model: str, spec: BackendSpec, batch_size: int = 16):
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"
        device_map: Any = "auto" if spec.gpus > 1 else {"": 0}
        self.model = load_causal_lm(model, dtype=getattr(torch, spec.dtype), device_map=device_map)
        self.model.eval()
        self.batch_size = batch_size
        torch.manual_seed(SEED)

    def _generate_batch(self, batch: list[list[int]], params: GenParams) -> list[list[str]]:
        torch = self.torch
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        width = max(len(ids) for ids in batch)
        input_ids = torch.tensor([[pad_id] * (width - len(ids)) + ids for ids in batch])
        attention = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in batch])
        sampling = {"do_sample": True, "temperature": params.temperature, "top_p": params.top_p}
        greedy = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=input_ids.to(self.model.device),
                attention_mask=attention.to(self.model.device),
                max_new_tokens=params.max_new_tokens,
                num_return_sequences=params.n,
                pad_token_id=pad_id,
                **(sampling if params.temperature > 0 else greedy),
            )
        texts = self.tokenizer.batch_decode(out[:, width:], skip_special_tokens=True)
        return [texts[i * params.n : (i + 1) * params.n] for i in range(len(batch))]

    def generate(self, prompts: list[list[int]], params: GenParams) -> list[list[str]]:
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        step = max(1, self.batch_size // params.n)
        results: dict[int, list[str]] = {}
        start = time.monotonic()
        for b, i in enumerate(range(0, len(order), step)):
            idx = order[i : i + step]
            for j, texts in zip(idx, self._generate_batch([prompts[k] for k in idx], params)):
                results[j] = texts
            if b % 10 == 0:
                log.info("hf: %d/%d prompts, %.0fs", len(results), len(prompts), time.monotonic() - start)
        return [results[i] for i in range(len(prompts))]


def load_causal_lm(model: str, **kwargs: Any) -> Any:
    """Load a (possibly multimodal) Gemma 3 or Qwen checkpoint for text generation."""
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(model, **kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(model, **kwargs)


def load_backend(model: str, spec: BackendSpec) -> Backend:
    log.info("loading %s with %s", model, spec)
    if spec.kind == "vllm":
        return VLLMBackend(model, spec)
    batch_size = 16 if spec.dtype == "float32" else 32
    return HFBackend(model, spec, batch_size=batch_size)
