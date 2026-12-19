# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.reasoning.abs_reasoning_parsers import ReasoningParser

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike


class MuseGlimmerReasoningParser(ReasoningParser):
    """Reasoning parser for the Muse Glimmer harmony-style chat format.

    The chat template ends the prompt with ``<|start|>assistant`` and the
    model answers with recipient-addressed messages::

        <|start|>assistant to=self<|message|>...reasoning...<|eom|>
        <|start|>assistant to=user<|message|>...answer...<|eot|>

    vLLM detokenizes generated text with ``skip_special_tokens=True`` by
    default, so the parser sees::

        " to=self<reasoning>assistant to=user<answer>"

    The leading ``" to=self"`` is the reasoning channel header (the prompt
    already supplied ``assistant``); ``"assistant to=user"`` starts the
    user-visible answer. A model that skips reasoning starts directly with
    ``" to=user"``; a truncated reasoning-only output has no boundary.
    """

    _SELF_HEADER = " to=self"
    _USER_HEADER = " to=user"
    _BOUNDARY = "assistant to=user"
    # Streaming holds back this many characters of reasoning until the
    # boundary is known, so a partial "assistant to=user" never leaks.
    _HOLDBACK = len(_BOUNDARY) - 1

    def __init__(self, tokenizer: "TokenizerLike", *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        self._boundary_ids: list[int] = list(
            self.model_tokenizer.encode(self._BOUNDARY, add_special_tokens=False)
        )

    # ------------------------------------------------------------------ #
    # text layout helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def _layout(cls, text: str) -> tuple[bool, int, int | None, int | None]:
        """Return (pending, r_start, r_end, c_start) for harmony text.

        pending: text is only a prefix of the reasoning header, emit nothing.
        r_end:   end of reasoning (== r_start when there is no reasoning).
        c_start: start of user-visible content, None if not reached yet.
        """
        if text == "" or cls._SELF_HEADER.startswith(text):
            return True, 0, None, None
        r_start = len(cls._SELF_HEADER) if text.startswith(cls._SELF_HEADER) else 0
        if text.startswith(cls._USER_HEADER):
            return False, 0, 0, len(cls._USER_HEADER)
        idx = text.find(cls._BOUNDARY, r_start)
        if idx == -1:
            return False, r_start, None, None
        return False, r_start, idx, idx + len(cls._BOUNDARY)

    @staticmethod
    def _clean(text: str | None) -> str | None:
        if text is None:
            return None
        # Harmless when skip_special_tokens=True; handles skip_special_tokens=False.
        if text.startswith("<|message|>"):
            text = text[len("<|message|>") :]
        if "<|eom|>" in text:
            text = text[: text.index("<|eom|>")]
        for suffix in ("<|eot|>", "<|eom|>"):
            if text.endswith(suffix):
                text = text[: -len(suffix)]
        return text or None

    # ------------------------------------------------------------------ #
    # token-id helpers (guided decoding / structured engines)
    # ------------------------------------------------------------------ #
    def _find_boundary(self, input_ids: Sequence[int]) -> int:
        """Return index just after the last 'assistant to=user' subsequence."""
        seq = self._boundary_ids
        n = len(seq)
        if not n or len(input_ids) < n:
            return -1
        for i in range(len(input_ids) - n, -1, -1):
            if list(input_ids[i : i + n]) == seq:
                return i + n
        return -1

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        return self._find_boundary(input_ids) != -1

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        if self._find_boundary(input_ids) != -1:
            return True
        return self.is_reasoning_end(list(delta_ids))

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        end = self._find_boundary(input_ids)
        if end == -1:
            return []
        return list(input_ids[end:])

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def extract_reasoning(
        self, model_output: str, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> tuple[str | None, str | None]:
        pending, r_start, r_end, c_start = self._layout(model_output)
        if pending:
            return None, None
        reasoning = (
            model_output[r_start:r_end] if r_end is not None else model_output[r_start:]
        )
        content = model_output[c_start:] if c_start is not None else None
        return self._clean(reasoning), self._clean(content)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        cur_pending, r_start, r_end, c_start = self._layout(current_text)
        if cur_pending:
            return None
        prev_pending, p_r_start, p_r_end, p_c_start = self._layout(previous_text)

        # ---- reasoning delta ----
        if prev_pending:
            emitted_r = 0
        elif p_r_end is not None:
            emitted_r = p_r_end - p_r_start
        else:
            emitted_r = max(0, len(previous_text) - p_r_start - self._HOLDBACK)

        if r_end is not None:
            emittable_r = r_end - r_start
        else:
            emittable_r = max(0, len(current_text) - r_start - self._HOLDBACK)
        r_delta = (
            current_text[r_start + emitted_r : r_start + emittable_r]
            if emittable_r > emitted_r
            else None
        )

        # ---- content delta ----
        emitted_c = (
            len(previous_text) - p_c_start
            if (not prev_pending and p_c_start is not None)
            else 0
        )
        cur_c = (len(current_text) - c_start) if c_start is not None else 0
        c_delta = (
            current_text[c_start + emitted_c : c_start + cur_c]
            if (c_start is not None and cur_c > emitted_c)
            else None
        )

        if not r_delta and not c_delta:
            return None
        return DeltaMessage(reasoning=r_delta or None, content=c_delta or None)
