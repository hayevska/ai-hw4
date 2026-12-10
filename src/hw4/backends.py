"""Text generation backends behind one interface: HF transformers or vLLM.

``hf`` (batched ``transformers.generate``) is the guaranteed backend; ``vllm``
is an optional speedup that lives in a separate venv (see ``hw4.pipeline``).
Prompts are rendered with the model's chat template and passed as token ids,
so both backends see the same input (no double BOS).
A backend spec is ``kind:dtype``, e.g. ``hf:float16`` or ``vllm:float16``.
Each process uses one GPU (pin it with ``CUDA_VISIBLE_DEVICES``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

from hw4.config import MAX_MODEL_LEN, SEED, is_smoke

log = logging.getLogger(__name__)

Messages = list[dict[str, str]]
KV_TOKEN_BUDGET = 24_000
MAX_BATCH = 64


@dataclass(frozen=True)
class BackendSpec:
    kind: str
    dtype: str

    @classmethod
    def parse(cls, text: str) -> "BackendSpec":
        kind, dtype = text.split(":")
        if kind not in ("vllm", "hf"):
            raise ValueError(f"unknown backend kind: {kind}")
        if dtype not in ("float16", "bfloat16", "float32"):
            raise ValueError(f"unknown dtype: {dtype}")
        return cls(kind, dtype)

    def __str__(self) -> str:
        return f"{self.kind}:{self.dtype}"


@dataclass(frozen=True)
class GenParams:
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    n: int = 1


class Backend(Protocol):
    tokenizer: Any
    template_kwargs: dict[str, Any]

    def generate(self, prompts: list[list[int]], params: GenParams) -> list[list[str]]:
        """``n`` completions for every prompt, in prompt order."""
        ...


def template_kwargs_for(model: str) -> dict[str, Any]:
    """Qwen3 must run without thinking; other models need nothing extra."""
    return {"enable_thinking": False} if "qwen3" in model.lower() else {}


def encode_chat(backend: Backend, messages: Messages) -> list[int]:
    """Token ids of a chat prompt that ends with the assistant turn header."""
    tokenizer = backend.tokenizer
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **backend.template_kwargs
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def is_multimodal(model: str) -> bool:
    from transformers import AutoConfig

    return hasattr(AutoConfig.from_pretrained(model), "vision_config")


def load_causal_lm(model: str, **kwargs: Any) -> Any:
    """Load a (possibly multimodal) Gemma 3 or a Qwen checkpoint for text generation."""
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(model, **kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(model, **kwargs)


class VLLMBackend:
    def __init__(self, model: str, spec: BackendSpec, chunk: int = 1024):
        from vllm import LLM

        kwargs: dict[str, Any] = {
            "model": model,
            "dtype": spec.dtype,
            "max_model_len": MAX_MODEL_LEN,
            "gpu_memory_utilization": 0.88,
            "seed": SEED,
            "enforce_eager": is_smoke(),
        }
        if is_multimodal(model):
            kwargs["limit_mm_per_prompt"] = {"image": 0}
        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.template_kwargs = template_kwargs_for(model)
        self.chunk = chunk

    def generate(self, prompts: list[list[int]], params: GenParams) -> list[list[str]]:
        from vllm import SamplingParams

        sampling = SamplingParams(
            n=params.n, temperature=params.temperature, top_p=params.top_p, max_tokens=params.max_new_tokens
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
    """Batched ``generate`` with left padding; prompts sorted by length; halves the batch on OOM."""

    def __init__(self, model: str, spec: BackendSpec, adapter: str | None = None):
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"
        self.template_kwargs = template_kwargs_for(model)
        self.model = load_causal_lm(model, dtype=getattr(torch, spec.dtype), device_map={"": 0})
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.eval()
        pad = self.tokenizer.pad_token_id
        self.pad_id = pad if pad is not None else self.tokenizer.eos_token_id
        torch.manual_seed(SEED)

    def _generate_batch(self, batch: list[list[int]], params: GenParams) -> list[list[str]]:
        torch = self.torch
        width = max(len(ids) for ids in batch)
        input_ids = torch.tensor([[self.pad_id] * (width - len(ids)) + ids for ids in batch])
        attention = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in batch])
        if params.temperature > 0:
            sampling = {"do_sample": True, "temperature": params.temperature, "top_p": params.top_p, "top_k": None}
        else:
            sampling = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=input_ids.to(self.model.device),
                attention_mask=attention.to(self.model.device),
                max_new_tokens=params.max_new_tokens,
                num_return_sequences=params.n,
                pad_token_id=self.pad_id,
                **sampling,
            )
        texts = self.tokenizer.batch_decode(out[:, width:], skip_special_tokens=True)
        return [texts[i * params.n : (i + 1) * params.n] for i in range(len(batch))]

    def _batch_size(self, prompt_len: int, params: GenParams) -> int:
        sequences = KV_TOKEN_BUDGET // (prompt_len + params.max_new_tokens)
        return max(1, min(MAX_BATCH, sequences) // params.n)

    def generate(self, prompts: list[list[int]], params: GenParams) -> list[list[str]]:
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results: dict[int, list[str]] = {}
        start, pos, shrink, batches = time.monotonic(), 0, 1, 0
        while pos < len(order):
            longest = len(prompts[order[min(len(order), pos + MAX_BATCH) - 1]])
            size = max(1, self._batch_size(longest, params) // shrink)
            idx = order[pos : pos + size]
            try:
                texts = self._generate_batch([prompts[i] for i in idx], params)
            except self.torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                shrink *= 2
                self.torch.cuda.empty_cache()
                log.info("hf: OOM at batch %d, halving", size)
                continue
            results.update(zip(idx, texts))
            pos += len(idx)
            batches += 1
            if batches % 10 == 0:
                log.info("hf: %d/%d prompts, %.0fs", pos, len(prompts), time.monotonic() - start)
        return [results[i] for i in range(len(prompts))]


def load_backend(model: str, spec: BackendSpec, adapter: str | None = None) -> Backend:
    log.info("loading %s with %s%s", model, spec, f" + adapter {adapter}" if adapter else "")
    if spec.kind == "vllm":
        if adapter:
            raise ValueError("adapters are served with the hf backend")
        return VLLMBackend(model, spec)
    return HFBackend(model, spec, adapter)
