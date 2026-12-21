"""Asynchronous phrase completion from a small local language model.

The letter and candidate bubbles come from RIME and never wait for a model.
This module is the optional second completion source: after the user pauses,
a Qwen2.5-0.5B ONNX model continues the text before the cursor with a few
short phrases.  Results are merged into the same ``completion`` bubble kind,
so the five-key flow and the projection rules do not change.

The model is deliberately used as a *continuation*, not as a chat assistant:
a few-shot ``prefix→suffix`` prompt is much more reliable for a 0.5B model
than an instruction.  Generation is sampled, so three samples give three
different candidate continuations, and duplicates are ranked first.
"""

from __future__ import annotations

import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b"
MAX_CONTEXT = 24
MAX_REMAINDER = 12
EOS_IDS = {151643, 151645}  # <|endoftext|>, <|im_end|>

# A 0.5B model follows "text→short continuation" far better than a paragraph
# of Chinese instructions.  The last line is the real context.
FEWSHOT = (
    "我想看→电影\n"
    "今天天气→怎么样\n"
    "你吃饭→了吗\n"
    "帮我打开→电视\n"
    "我明天→去公园\n"
    "这个电影→不错\n"
)

_CJK = re.compile(r"[\u3400-\u9fff]")
_SPLIT = re.compile(r"[\n。！？，、；：,.!?;:…~～]")


def _clean(text: str, before: str) -> str:
    """First line, cut at sentence punctuation, keep short Chinese only."""
    line = text.split("\n", 1)[0].strip()
    line = _SPLIT.split(line, 1)[0].strip(" \t\"'“”‘’（）()[]【】")
    if not (1 <= len(line) <= MAX_REMAINDER):
        return ""
    if not _CJK.search(line):
        return ""
    if any(not ("\u3400" <= ch <= "\u9fff") for ch in line):
        return ""
    # Do not offer text that is already part of what the user typed; the model
    # sometimes echoes the context instead of continuing it.  A single
    # character is different: "好" after "你好" is a real continuation.
    if len(line) >= 2 and (line in before or before.endswith(line)):
        return ""
    return line


@dataclass
class Completion:
    text: str
    p: float


@dataclass(frozen=True)
class Suggestion:
    """A scored continuation, shaped like a phrase-store suggestion."""

    text: str
    label: str
    p: float
    source: str = "AI"
    full: str = ""


class QwenCompleter:
    """Lazy ONNX wrapper.  ``suggest`` has the same shape as CompletionStore."""

    def __init__(
        self,
        model_dir: Path | str = MODEL_DIR,
        samples: int = 1,
        max_new: int = 8,
        temperature: float = 0.65,
        top_k: int = 30,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.samples = max(1, samples)
        self.max_new = max_new
        self.temperature = temperature
        self.top_k = top_k
        self._lock = threading.Lock()
        self._tok = None
        self._sess = None
        self._names: list[str] = []
        self._cache: dict[str, list[Completion]] = {}
        self.last_ms = 0.0
        self.last_error = ""

    # ------------------------------------------------------------------
    # model
    # ------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self._sess is not None

    def load(self) -> None:
        if self._sess is not None:
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            path = self.model_dir / "onnx" / "model_q4f16.onnx"
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
            self._sess = ort.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            )
            self._names = [o.name for o in self._sess.get_outputs()]
            self._tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            self.last_error = ""
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------

    def record(self, text: str) -> None:
        """CompletionStore interface; the model has no per-user history."""
        return

    def suggest(
        self, before: str, after: str = "", limit: int = 3
    ) -> list[Suggestion]:
        before = before[-MAX_CONTEXT:]
        # Only complete at the end of the current line; an after-cursor text or
        # a bare one-character context is not worth a model call.
        if after.strip() or len(before.strip()) < 2:
            return []
        key = before
        with self._lock:
            cached = self._cache.get(key)
            if cached is None:
                started = time.perf_counter()
                cached = self._complete(before)
                self.last_ms = (time.perf_counter() - started) * 1000.0
                if len(self._cache) > 64:
                    self._cache.clear()
                self._cache[key] = cached
        return [
            Suggestion(
                text=item.text,
                label=item.text,
                p=item.p,
                source="AI",
                full=before + item.text,
            )
            for item in cached[:limit]
        ]

    def _complete(self, before: str) -> list[Completion]:
        self.load()
        prompt = FEWSHOT + before.replace("\n", " ")[-MAX_CONTEXT:] + "→"
        texts = self._generate(prompt)
        counts: dict[str, int] = {}
        order: list[str] = []
        for raw in texts:
            text = _clean(raw, before)
            if not text:
                continue
            if text not in counts:
                order.append(text)
            counts[text] = counts.get(text, 0) + 1
        # A phrase produced by two samples is more trustworthy than a one-off.
        out = [
            Completion(text=text, p=min(0.2, 0.08 + 0.05 * counts[text]))
            for text in order
        ]
        out.sort(key=lambda c: counts[c.text], reverse=True)
        return out

    def _generate(self, prompt: str) -> list[str]:
        assert self._sess is not None and self._tok is not None
        ids = self._tok.encode(prompt).ids
        n = len(ids)
        rows = self.samples
        feeds = {
            "input_ids": np.tile(np.array(ids, dtype=np.int64), (rows, 1)),
            "attention_mask": np.ones((rows, n), dtype=np.int64),
            "position_ids": np.tile(np.arange(n, dtype=np.int64), (rows, 1)),
        }
        for layer in range(24):
            for part in ("key", "value"):
                feeds[f"past_key_values.{layer}.{part}"] = np.zeros(
                    (rows, 2, 0, 64), dtype=np.float32
                )
        out = self._sess.run(None, feeds)
        logits = out[self._names.index("logits")]
        present = self._keep_present(out)

        rng = np.random.default_rng()
        generated: list[list[int]] = [[] for _ in range(rows)]
        alive = [True] * rows
        cur = n
        for _ in range(self.max_new):
            step = [0] * rows
            for row in range(rows):
                if not alive[row]:
                    step[row] = 151645
                    continue
                next_id = self._pick(logits[row, -1], rng)
                generated[row].append(next_id)
                step[row] = next_id
                if next_id in EOS_IDS:
                    alive[row] = False
            if not any(alive):
                break
            feeds = {
                "input_ids": np.array([[i] for i in step], dtype=np.int64),
                "attention_mask": np.ones((rows, cur + 1), dtype=np.int64),
                "position_ids": np.full((rows, 1), cur, dtype=np.int64),
            }
            for name, value in present.items():
                feeds[name.replace("present.", "past_key_values.")] = value
            out = self._sess.run(None, feeds)
            logits = out[self._names.index("logits")]
            present = self._keep_present(out)
            cur += 1
        return [
            self._tok.decode(
                [i for i in row if i not in EOS_IDS], skip_special_tokens=True
            )
            for row in generated
        ]

    def _pick(self, row: np.ndarray, rng: np.random.Generator) -> int:
        row = row.astype(np.float64)
        if self.temperature <= 0:
            return int(np.argmax(row))
        row /= self.temperature
        k = min(self.top_k, row.shape[0])
        idx = np.argpartition(-row, k - 1)[:k]
        probs = np.exp(row[idx] - row[idx].max())
        probs /= probs.sum()
        return int(rng.choice(idx, p=probs))

    def _keep_present(self, out: list) -> dict[str, np.ndarray]:
        return {
            name: value
            for name, value in zip(self._names, out)
            if name.startswith("present.")
        }


class AsyncCompleter:
    """Debounce and run model calls off the input thread, latest context wins."""

    def __init__(
        self,
        completer: QwenCompleter,
        on_result: Callable[[str, list[Suggestion]], None],
        debounce: float = 0.4,
    ) -> None:
        self.completer = completer
        self.on_result = on_result
        self.debounce = debounce
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=1)
        self._stopped = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def request(self, context: str) -> None:
        if self._stopped:
            return
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(context)
        except queue.Full:
            pass

    def stop(self) -> None:
        """End this connection's worker, dropping any waiting context."""
        self._stopped = True
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def _run(self) -> None:
        while True:
            context = self._queue.get()
            if context is None:
                return
            time.sleep(self.debounce)
            if not self._queue.empty():
                continue  # a newer context is already waiting
            try:
                result = self.completer.suggest(context)
            except Exception:  # a model failure must never break typing
                if os.environ.get("BORCIM_LLM_DEBUG"):
                    import traceback

                    traceback.print_exc()
                result = []
            if self._stopped or not self._queue.empty():
                continue
            try:
                self.on_result(context, result)
            except Exception:
                if os.environ.get("BORCIM_LLM_DEBUG"):
                    import traceback

                    traceback.print_exc()


def enabled() -> bool:
    """LLM completion is opt-out; it also needs the model files to exist."""
    if os.environ.get("BORCIM_LLM", "1") in {"0", "false", "off"}:
        return False
    return (MODEL_DIR / "onnx" / "model_q4f16.onnx").exists()


_shared: QwenCompleter | None = None
_shared_lock = threading.Lock()


def shared_completer() -> QwenCompleter:
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = QwenCompleter()
    return _shared
