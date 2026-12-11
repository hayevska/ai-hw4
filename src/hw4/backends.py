"""Text generation backends behind one interface: HF transformers or vLLM.

``hf`` (batched ``transformers.generate``) is the guaranteed backend; ``vllm``
is an optional speedup that lives in a separate venv (see ``hw4.pipeline``).
Prompts are rendered with the model's chat template and passed as token ids,
so both backends see the same input (no double BOS).

A backend spec is ``kind:precision``.  Precisions:
- ``float16``: plain fp16 (Gemma 3 overflows in fp16 on T4 -> garbled text);
- ``float16res``: fp16 weights and fp16 matmuls (autocast), but the residual
  stream kept in fp32 by casting the embedding output; avoids the overflow at
  close to fp16 speed;
- ``bfloat16``: no overflow, but T4 has no bf16 tensor cores (several times slower);
- ``float32``.
Each process uses one GPU (pin it with ``CUDA_VISIBLE_DEVICES``).
Every ``generate`` call leaves throughput numbers in ``last_stats``.
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from hw4.config import MAX_MODEL_LEN, SEED, is_smoke

log = logging.getLogger(__name__)

Messages = list[dict[str, str]]
KV_TOKEN_BUDGET = 24_000
MAX_BATCH = 64
FIRST_ROUND_TOKENS = 160
PRECISIONS = ("float16", "float16res", "bfloat16", "float32")
END_OF_TURN_TOKENS = ("<end_of_turn>", "<|im_end|>", "<|endoftext|>")


@dataclass(frozen=True)
class BackendSpec:
    kind: str
    dtype: str

    @classmethod
    def parse(cls, text: str) -> "BackendSpec":
        kind, dtype = text.split(":")
        if kind not in ("vllm", "hf"):
            raise ValueError(f"unknown backend kind: {kind}")
        if dtype not in PRECISIONS:
            raise ValueError(f"unknown precision: {dtype}")
        return cls(kind, dtype)

    def __str__(self) -> str:
        return f"{self.kind}:{self.dtype}"


@dataclass(frozen=True)
class GenParams:
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    n: int = 1


@dataclass
class GenStats:
    """Throughput of one ``generate`` call (all sequences, all batches)."""

    prompts: int = 0
    sequences: int = 0
    batches: int = 0
    seconds: float = 0.0
    steps: int = 0
    new_tokens: int = 0
    capped: int = 0
    batch_sizes: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompts": self.prompts, "sequences": self.sequences, "batches": self.batches,
            "seconds": round(self.seconds, 1), "new_tokens": self.new_tokens,
            "tok_per_s": round(self.new_tokens / self.seconds, 1) if self.seconds else 0.0,
            "mean_new_tokens": round(self.new_tokens / self.sequences, 1) if self.sequences else 0.0,
            "capped": self.capped, "max_batch": max(self.batch_sizes, default=0), "decode_steps": self.steps,
        }


class Backend(Protocol):
    tokenizer: Any
    template_kwargs: dict[str, Any]
    last_stats: GenStats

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


def torch_dtype(precision: str) -> Any:
    import torch

    return torch.float16 if precision == "float16res" else getattr(torch, precision)


def enable_fp32_residual(model: Any) -> None:
    """Make the residual stream fp32: cast the (scaled) embedding output to float32.

    Gemma's RMSNorm returns the dtype of its input, and residual additions
    promote fp16 + fp32 to fp32, so the stream stays fp32 through all layers
    while linear layers run in fp16 under autocast.
    """
    model.get_input_embeddings().register_forward_hook(lambda _module, _inputs, output: output.float())


def autocast_for(precision: str) -> contextlib.AbstractContextManager:
    import torch

    if precision == "float16res":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def load_causal_lm(model: str, precision: str, **kwargs: Any) -> Any:
    """Load a (possibly multimodal) Gemma 3 or a Qwen checkpoint for text generation."""
    from transformers import AutoModelForCausalLM

    kwargs["dtype"] = torch_dtype(precision)
    try:
        loaded = AutoModelForCausalLM.from_pretrained(model, **kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText

        loaded = AutoModelForImageTextToText.from_pretrained(model, **kwargs)
    if precision == "float16res":
        enable_fp32_residual(loaded)
    return loaded


def stop_token_ids(tokenizer: Any, generation_config: Any = None) -> list[int]:
    """EOS ids from the generation config and tokenizer plus end-of-turn tokens."""
    ids: set[int] = set()
    configured = getattr(generation_config, "eos_token_id", None)
    if configured is not None:
        ids.update(configured if isinstance(configured, list) else [configured])
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    vocab = tokenizer.get_vocab()
    ids.update(vocab[t] for t in END_OF_TURN_TOKENS if t in vocab)
    return sorted(ids)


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
        self.last_stats = GenStats()

    def generate(self, prompts: list[list[int]], params: GenParams) -> list[list[str]]:
        from vllm import SamplingParams

        sampling = SamplingParams(
            n=params.n, temperature=params.temperature, top_p=params.top_p, max_tokens=params.max_new_tokens
        )
        stats = GenStats(prompts=len(prompts))
        results: list[list[str]] = []
        start = time.monotonic()
        for i in range(0, len(prompts), self.chunk):
            batch = [{"prompt_token_ids": ids} for ids in prompts[i : i + self.chunk]]
            outputs = self.llm.generate(batch, sampling, use_tqdm=False)
            for out in outputs:
                results.append([o.text for o in out.outputs])
                lengths = [len(o.token_ids) for o in out.outputs]
                stats.new_tokens += sum(lengths)
                stats.capped += sum(n >= params.max_new_tokens for n in lengths)
                stats.sequences += len(lengths)
            stats.batches += 1
            stats.batch_sizes.append(len(batch))
            log.info("vllm: %d/%d prompts, %.0fs", len(results), len(prompts), time.monotonic() - start)
        stats.seconds = time.monotonic() - start
        self.last_stats = stats
        return results


class HFBackend:
    """Batched ``generate`` with left padding; prompts sorted by length; halves the batch on OOM."""

    def __init__(self, model: str, spec: BackendSpec, adapter: str | None = None):
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.precision = spec.dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"
        self.template_kwargs = template_kwargs_for(model)
        self.model = load_causal_lm(model, spec.dtype, device_map={"": 0})
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.eval()
        # Compiling the forward for every new batch shape costs more than it saves here.
        self.model.generation_config.disable_compile = True
        pad = self.tokenizer.pad_token_id
        self.pad_id = pad if pad is not None else self.tokenizer.eos_token_id
        self.stop_ids = stop_token_ids(self.tokenizer, self.model.generation_config)
        self.last_stats = GenStats()
        torch.manual_seed(SEED)

    def _generate_batch(self, batch: list[list[int]], params: GenParams, max_new: int, stats: GenStats) -> list[list[int]]:
        """Greedy or sampled continuation (one sequence per row); returns new tokens up to the first stop."""
        torch = self.torch
        width = max(len(ids) for ids in batch)
        input_ids = torch.tensor([[self.pad_id] * (width - len(ids)) + ids for ids in batch])
        attention = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in batch])
        if params.temperature > 0:
            sampling = {"do_sample": True, "temperature": params.temperature, "top_p": params.top_p, "top_k": None}
        else:
            sampling = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        start = time.monotonic()
        with torch.inference_mode(), autocast_for(self.precision):
            out = self.model.generate(
                input_ids=input_ids.to(self.model.device),
                attention_mask=attention.to(self.model.device),
                max_new_tokens=max_new,
                pad_token_id=self.pad_id,
                eos_token_id=self.stop_ids,
                **sampling,
            )
        seconds = time.monotonic() - start
        new_tokens = [_until_stop(row, self.stop_ids) for row in out[:, width:].tolist()]
        lengths = [len(t) for t in new_tokens]
        stats.new_tokens += sum(lengths)
        stats.batches += 1
        stats.batch_sizes.append(len(batch))
        stats.steps += out.shape[1] - width
        log.info("hf batch: %d seqs, width %d, steps %d, max/mean new %d/%.0f, %.1fs, %.0f tok/s",
                 len(batch), width, out.shape[1] - width, max(lengths), sum(lengths) / len(lengths),
                 seconds, sum(lengths) / max(seconds, 1e-6))
        return new_tokens

    def _batch_size(self, prompt_len: int, max_new: int) -> int:
        return max(1, min(MAX_BATCH, KV_TOKEN_BUDGET // (prompt_len + max_new)))

    def _run_round(self, seqs: list[list[int]], todo: list[int], params: GenParams, max_new: int,
                   stats: GenStats) -> dict[int, list[int]]:
        """Generate up to ``max_new`` tokens for the sequences in ``todo`` (sorted by length, OOM-safe)."""
        order = sorted(todo, key=lambda i: len(seqs[i]))
        produced: dict[int, list[int]] = {}
        pos, shrink = 0, 1
        while pos < len(order):
            longest = len(seqs[order[min(len(order), pos + MAX_BATCH) - 1]])
            size = max(1, self._batch_size(longest, max_new) // shrink)
            idx = order[pos : pos + size]
            try:
                outputs = self._generate_batch([seqs[i] for i in idx], params, max_new, stats)
            except self.torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                shrink *= 2
                self.torch.cuda.empty_cache()
                log.info("hf: OOM at batch %d, halving", size)
                continue
            produced.update(zip(idx, outputs))
            pos += len(idx)
        return produced

    def generate(self, prompts: list[list[int]], params: GenParams) -> list[list[str]]:
        """Two rounds: every sequence gets ``FIRST_ROUND_TOKENS``; only unfinished ones continue.

        A batch runs until its longest member stops, so continuing the few long
        sequences separately saves most of the wasted decoding steps.
        """
        seqs = [list(p) for p in prompts for _ in range(params.n)]
        new: list[list[int]] = [[] for _ in seqs]
        stats = GenStats(prompts=len(prompts), sequences=len(seqs))
        start = time.monotonic()
        todo = list(range(len(seqs)))
        for limit in sorted({min(FIRST_ROUND_TOKENS, params.max_new_tokens), params.max_new_tokens}):
            budget = limit - (len(new[todo[0]]) if todo else 0)
            for i, tokens in self._run_round(seqs, todo, params, budget, stats).items():
                new[i].extend(tokens)
                seqs[i].extend(tokens)
            todo = [i for i in todo if not _stopped(new[i], self.stop_ids) and len(new[i]) < params.max_new_tokens]
            if not todo:
                break
        stats.capped = sum(len(t) >= params.max_new_tokens and not _stopped(t, self.stop_ids) for t in new)
        stats.seconds = time.monotonic() - start
        self.last_stats = stats
        log.info("hf generate: %s", stats.as_dict())
        texts = self.tokenizer.batch_decode(new, skip_special_tokens=True)
        return [texts[i * params.n : (i + 1) * params.n] for i in range(len(prompts))]


def _until_stop(tokens: list[int], stop_ids: list[int]) -> list[int]:
    """Tokens up to and including the first stop token (padding after it is dropped)."""
    for pos, token in enumerate(tokens):
        if token in stop_ids:
            return tokens[: pos + 1]
    return tokens


def _stopped(tokens: list[int], stop_ids: list[int]) -> bool:
    return bool(tokens) and tokens[-1] in stop_ids


def load_backend(model: str, spec: BackendSpec, adapter: str | None = None) -> Backend:
    log.info("loading %s with %s%s", model, spec, f" + adapter {adapter}" if adapter else "")
    if spec.kind == "vllm":
        if adapter:
            raise ValueError("adapters are served with the hf backend")
        return VLLMBackend(model, spec)
    return HFBackend(model, spec, adapter)
