"""Model backends used by the clinical agents and report editors."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Protocol


class TextGenerationBackend(Protocol):
    def generate(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int
    ) -> str:
        ...


class VisionGenerationBackend(Protocol):
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: Path,
        max_new_tokens: int,
    ) -> str:
        ...


class OpenAICompatibleBackend:
    """Greedy chat generation through an OpenAI-compatible local endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "local",
        extra_body: dict[str, Any] | None = None,
    ):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=base_url.rstrip("/") + "/", api_key=api_key)
        self.extra_body = extra_body or {}

    @classmethod
    def from_environment(
        cls,
        model: str,
        base_url_variable: str,
        api_key_variable: str,
        extra_body: dict[str, Any] | None = None,
    ) -> "OpenAICompatibleBackend":
        base_url = os.environ.get(base_url_variable)
        if not base_url:
            raise RuntimeError(
                f"set {base_url_variable} to the OpenAI-compatible model endpoint"
            )
        api_key = os.environ.get(api_key_variable, "local")
        return cls(
            model=model,
            base_url=base_url,
            api_key=api_key,
            extra_body=extra_body,
        )

    def complete(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int
    ) -> tuple[str, str | None]:
        """Return the generated text together with the reported finish reason."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=max_new_tokens,
            extra_body=self.extra_body,
        )
        choice = response.choices[0]
        content = choice.message.content
        if not content:
            raise RuntimeError("model endpoint returned an empty response")
        return content.strip(), choice.finish_reason

    def generate(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int
    ) -> str:
        content, _ = self.complete(system_prompt, user_prompt, max_new_tokens)
        return content


def _resolve_dtype(torch_module: Any, dtype_name: str) -> Any:
    try:
        return getattr(torch_module, dtype_name)
    except AttributeError as exc:
        raise ValueError(f"unsupported torch dtype: {dtype_name}") from exc


class TransformersTextBackend:
    """Lazy text-only backend for a local checkpoint with an optional PEFT adapter."""

    def __init__(
        self,
        base_checkpoint: Path,
        adapter_checkpoint: Path | None,
        dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        self.base_checkpoint = base_checkpoint
        self.adapter_checkpoint = adapter_checkpoint
        self.dtype = dtype
        self.device_map = device_map
        self._model: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.base_checkpoint)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.base_checkpoint,
            torch_dtype=_resolve_dtype(torch, self.dtype),
            device_map=self.device_map,
        )
        if self.adapter_checkpoint is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "install the local inference dependencies to load PEFT adapters"
                ) from exc
            self._model = PeftModel.from_pretrained(
                self._model, self.adapter_checkpoint
            )
        self._model.eval()
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

    def generate(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int
    ) -> str:
        self._load()
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # The template already carries the special tokens of the chat format.
        inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        model_device = next(self._model.parameters()).device
        inputs = {key: value.to(model_device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()

    def release(self) -> None:
        if self._model is None:
            return
        import torch

        self._model = None
        self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TransformersVisionBackend:
    """Lazy multimodal backend that always supplies the current image tensor."""

    def __init__(
        self,
        base_checkpoint: Path,
        adapter_checkpoint: Path | None,
        dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        self.base_checkpoint = base_checkpoint
        self.adapter_checkpoint = adapter_checkpoint
        self.dtype = dtype
        self.device_map = device_map
        self._model: Any = None
        self._processor: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.base_checkpoint)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.base_checkpoint,
            torch_dtype=_resolve_dtype(torch, self.dtype),
            device_map=self.device_map,
        )
        if self.adapter_checkpoint is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "install the local inference dependencies to load PEFT adapters"
                ) from exc
            self._model = PeftModel.from_pretrained(
                self._model, self.adapter_checkpoint
            )
        self._model.eval()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: Path,
        max_new_tokens: int,
    ) -> str:
        self._load()
        import torch
        from PIL import Image

        if not image_path.is_file():
            raise FileNotFoundError(f"current study image not found: {image_path}")
        image = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        parameter = next(self._model.parameters())
        inputs = inputs.to(device=parameter.device, dtype=parameter.dtype)
        prompt_length = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        generated = output[0, prompt_length:]
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        return tokenizer.decode(generated, skip_special_tokens=True).strip()

    def release(self) -> None:
        if self._model is None:
            return
        import torch

        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
