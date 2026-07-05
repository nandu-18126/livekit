import asyncio
from dataclasses import dataclass
import base64
import io
import logging
import os
import re
import sys
import time

if sys.platform == "win32":
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, llm, room_io, tts
from livekit.agents.metrics import EOUMetrics, LLMMetrics, TTSMetrics, UsageCollector, log_metrics
import httpx
import av

try:
    from livekit.plugins import sarvam
except ImportError:
    sarvam = None

load_dotenv()

logger = logging.getLogger("livekit-voice-agent")

DEFAULT_STT_MODEL = os.getenv("STT_MODEL", "sarvam/saaras:v3")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "sarvam-30b")
DEFAULT_TTS_MODEL = os.getenv("TTS_MODEL", "bulbul:v3")
DEFAULT_TTS_LANGUAGE_CODE = os.getenv("SARVAM_LANGUAGE_CODE", "en-IN")
DEFAULT_TTS_VOICE = os.getenv("SARVAM_SPEAKER", "shubh")
DEFAULT_SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
DEFAULT_MIN_SPEECH_DURATION = float(os.getenv("MIN_SPEECH_DURATION", "0.03"))
DEFAULT_MIN_SILENCE_DURATION = float(os.getenv("MIN_SILENCE_DURATION", "0.05"))
DEFAULT_MIN_ENDPOINTING_DELAY = float(os.getenv("MIN_ENDPOINTING_DELAY", "0.0"))
DEFAULT_MAX_ENDPOINTING_DELAY = float(os.getenv("MAX_ENDPOINTING_DELAY", "0.2"))
DEFAULT_MIN_CONSECUTIVE_SPEECH_DELAY = float(os.getenv("MIN_CONSECUTIVE_SPEECH_DELAY", "0.0"))
DEFAULT_FALSE_INTERRUPTION_TIMEOUT = float(os.getenv("FALSE_INTERRUPTION_TIMEOUT", "0.2"))
DEFAULT_LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
DEFAULT_LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "200"))

SYSTEM_INSTRUCTIONS = (
    "You are a voice assistant. "
    "Reply directly with the spoken answer only. "
    "Do not think out loud. Do not number steps. Do not analyse. "
    "Just say the answer."
)

LANGUAGE_TO_TTS_CODE = {
    "English": "en-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Hindi": "hi-IN",
}

LANGUAGE_TO_SCRIPT_RANGES = {
    "Tamil": ((0x0B80, 0x0BFF),),
    "Telugu": ((0x0C00, 0x0C7F),),
    "Hindi": ((0x0900, 0x097F),),
}

TELUGU_HINT_WORDS = (
    "nenu",
    "meeru",
    "nuvvu",
    "naku",
    "naaku",
    "mee",
    "andi",
    "ledu",
    "emi",
    "ela",
    "enduku",
    "chala",
    "bagundi",
    "bagunnanu",
    "cheppu",
    "cheppandi",
    "cheyyi",
    "cheyali",
    "avunu",
    "kadu",
    "illa",
    "ippudu",
    "ikkada",
    "akkada",
    "kuda",
    "vallu",
    "vaddu",
    "emo",
    "emito",
    "unna",
    "unnanu",
    "vasthanu",
    "vastanu",
    "repu",
)

TAMIL_HINT_WORDS = (
    "vanakkam",
    "naan",
    "naanum",
    "naanga",
    "enaku",
    "ennaku",
    "unga",
    "neenga",
    "ungal",
    "ungaluku",
    "unakku",
    "irukku",
    "irukka",
    "irukken",
    "nalla",
    "nallaa",
    "romba",
    "konjam",
    "enna",
    "ennoda",
    "eppadi",
    "epdi",
    "enga",
    "inga",
    "anga",
    "idhu",
    "adhu",
    "illai",
    "sari",
    "seri",
    "paarunga",
    "sollunga",
    "pannunga",
    "pannura",
    "mudiyuma",
    "theriyala",
    "theriyaadhu",
    "illena",
    "illa",
    "appo",
    "ippo",
    "ippa",
    "saaptiya",
    "saapidu",
    "saaptu",
    "help",
    "vena",
    "venum",
    "irukala",
    "irukkala",
    "irukeenga",
)


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\u0900-\u0dff]+", " ", text.lower()).strip()


def _contains_script(text: str, start: int, end: int) -> bool:
    return any(start <= ord(ch) <= end for ch in text)


def _score_language(text: str, hints: tuple[str, ...]) -> int:
    normalized = _normalize_text(text)
    tokens = set(normalized.split())
    return sum(1 for hint in hints if hint in tokens)


def _looks_like_romanized_telugu(text: str) -> bool:
    normalized = _normalize_text(text)
    score = _score_language(text, TELUGU_HINT_WORDS)
    return score >= 2 or any(part in normalized for part in ("nenu", "naku", "nuvvu", "cheppu", "ippudu"))


def _looks_like_romanized_tamil(text: str) -> bool:
    normalized = _normalize_text(text)
    score = _score_language(text, TAMIL_HINT_WORDS)
    return score >= 2 or any(part in normalized for part in ("naan", "enaku", "unga", "neenga", "romba", "vanakkam", "sollu"))


def _detect_language(text: str | None, transcript_language: str | None) -> str:
    if text:
        if _contains_script(text, 0x0900, 0x097F):
            return "Hindi"
        if _contains_script(text, 0x0C00, 0x0C7F):
            return "Telugu"
        if _contains_script(text, 0x0B80, 0x0BFF):
            return "Tamil"
        if _looks_like_romanized_tamil(text):
            return "Tamil"
        if _looks_like_romanized_telugu(text):
            return "Telugu"

    lang = (transcript_language or "").lower()
    if lang.startswith("ta"):
        return "Tamil"
    if lang.startswith("te"):
        return "Telugu"
    if lang.startswith("hi"):
        return "Hindi"
    if lang.startswith("en"):
        return "English"
    return "English"


def _sanitize_tts_text(text: str, language: str) -> str:
    text = _strip_think_blocks(text).strip()
    if not text:
        return ""

    cleaned = re.sub(r"[^\w\s\u0900-\u0dff.,!?;:'\"()\-\u0964]", "", text, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if cleaned else text


class _SanitizedSarvamStream:
    def __init__(self, inner_stream, language_getter, on_first_audio=None):
        self._inner_stream = inner_stream
        self._language_getter = language_getter
        self._on_first_audio = on_first_audio
        self._first_audio_reported = False

    async def __aenter__(self):
        await self._inner_stream.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return await self._inner_stream.__aexit__(exc_type, exc, tb)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._inner_stream.__anext__()
        if not self._first_audio_reported and self._on_first_audio is not None:
            self._first_audio_reported = True
            self._on_first_audio()
        return item

    def push_text(self, text: str):
        sanitized = _sanitize_tts_text(text, self._language_getter())
        if os.getenv("DEBUG_TTS_TEXT") == "1":
            print(f"TTS INPUT [{self._language_getter()}]: {sanitized!r}", flush=True)
        if not sanitized:
            return None
        return self._inner_stream.push_text(sanitized)

    def flush(self):
        return self._inner_stream.flush()

    def end_input(self):
        return self._inner_stream.end_input()

    async def aclose(self):
        return await self._inner_stream.aclose()


@dataclass
class _SarvamTTSConfig:
    api_key: str
    model: str
    speaker: str
    target_language_code: str
    speech_sample_rate: int = 22050
    pitch: float = 0.0
    pace: float = 1.0
    loudness: float = 1.0
    enable_preprocessing: bool = True
    base_url: str = "https://api.sarvam.ai/text-to-speech"


class SanitizedSarvamTTS(tts.TTS):
    def __init__(self, config: _SarvamTTSConfig, on_first_audio=None):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=config.speech_sample_rate,
            num_channels=1,
        )
        self._config = config
        self._on_first_audio = on_first_audio
        self._rest_client = httpx.AsyncClient(
            follow_redirects=True,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=20, keepalive_expiry=120),
        )

    @property
    def provider(self):
        return "sarvam"

    @property
    def model(self):
        return self._config.model

    def update_options(self, **kwargs):
        target_language_code = kwargs.get("target_language_code")
        if target_language_code:
            self._config.target_language_code = target_language_code
            print(f"TTS SWITCHING TO: {target_language_code}", flush=True)
        inner_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in {"model", "speaker", "pitch", "pace", "loudness", "enable_preprocessing", "send_completion_event"}
        }
        if "model" in inner_kwargs and inner_kwargs["model"]:
            self._config.model = inner_kwargs["model"]
        if "speaker" in inner_kwargs and inner_kwargs["speaker"]:
            self._config.speaker = inner_kwargs["speaker"]
        if "pitch" in inner_kwargs and inner_kwargs["pitch"] is not None:
            self._config.pitch = inner_kwargs["pitch"]
        if "pace" in inner_kwargs and inner_kwargs["pace"] is not None:
            self._config.pace = inner_kwargs["pace"]
        if "loudness" in inner_kwargs and inner_kwargs["loudness"] is not None:
            self._config.loudness = inner_kwargs["loudness"]
        if "enable_preprocessing" in inner_kwargs and inner_kwargs["enable_preprocessing"] is not None:
            self._config.enable_preprocessing = inner_kwargs["enable_preprocessing"]
        return None

    def stream(self, *, conn_options):
        raise NotImplementedError("streaming is disabled for Sarvam TTS; use synthesize()")

    def synthesize(self, text: str, *, conn_options):
        sanitized = _sanitize_tts_text(text, self._current_language_name())
        if os.getenv("DEBUG_TTS_TEXT") == "1":
            print(f"TTS INPUT [{self._current_language_name()}]: {sanitized!r}", flush=True)
        return _SarvamRestChunkedStream(
            tts=self,
            input_text=sanitized,
            conn_options=conn_options,
        )

    async def aclose(self):
        await self._rest_client.aclose()
        return None

    def _current_language_name(self) -> str:
        return {
            "en-IN": "English",
            "ta-IN": "Tamil",
            "te-IN": "Telugu",
            "hi-IN": "Hindi",
        }.get(self._config.target_language_code, "English")

    async def _run_rest_synthesis(self, text: str, output_emitter: tts.AudioEmitter) -> None:
        payload = {
            "target_language_code": self._config.target_language_code,
            "text": text,
            "speaker": self._config.speaker,
            "pace": self._config.pace,
            "speech_sample_rate": self._config.speech_sample_rate,
            "enable_preprocessing": self._config.enable_preprocessing,
            "model": self._config.model,
        }
        if self._config.model == "bulbul:v2":
            payload["pitch"] = self._config.pitch
            payload["loudness"] = self._config.loudness
        headers = {
            "api-subscription-key": self._config.api_key,
            "Content-Type": "application/json",
        }

        response = await self._rest_client.post(
            url=self._config.base_url,
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(20.0, connect=10.0),
        )

        if response.status_code >= 400:
            raise agents.APIStatusError(
                response.text or "Sarvam TTS REST request failed",
                status_code=response.status_code,
                body=response.text,
                retryable=response.status_code >= 500 or response.status_code == 429,
            )

        data = response.json()
        request_id = str(data.get("request_id") or "sarvam-rest")
        audios = data.get("audios") or data.get("audio") or []
        if isinstance(audios, str):
            audios = [audios]

        if not audios:
            raise agents.APIError(f"Sarvam TTS returned no audio for text: {text}")

        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._config.speech_sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
            stream=False,
        )

        for encoded_audio in audios:
            audio_bytes = base64.b64decode(encoded_audio)
            pcm_bytes = _decode_audio_blob_to_pcm(audio_bytes, self._config.speech_sample_rate)
            if pcm_bytes:
                output_emitter.push(pcm_bytes)


def _decode_audio_blob_to_pcm(audio_bytes: bytes, sample_rate: int) -> bytes:
    container = av.open(io.BytesIO(audio_bytes))
    try:
        if len(container.streams.audio) == 0:
            raise ValueError("no audio stream found")

        audio_stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        pcm_chunks: list[bytes] = []
        for frame in container.decode(audio_stream):
            frames = resampler.resample(frame)
            for f in frames:
                pcm_chunks.append(f.to_ndarray().tobytes())
        return b"".join(pcm_chunks)
    finally:
        container.close()


class _SarvamRestChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts, input_text: str, conn_options) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        await self._tts._run_rest_synthesis(self._input_text, output_emitter)


@dataclass
class _SarvamLLMConfig:
    model: str
    api_key: str
    base_url: str = "https://api.sarvam.ai/v1"


class _SarvamChatStream(llm.LLMStream):
    def __init__(
        self,
        parent: "SarvamLLM",
        *,
        chat_ctx: llm.ChatContext,
        tools: list,
        conn_options,
    ) -> None:
        super().__init__(parent, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._parent = parent

    async def _run(self) -> None:
        messages, _ = self._chat_ctx.to_provider_format("openai")
        url = f"{self._parent._config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._parent._config.api_key}",
            "api-subscription-key": self._parent._config.api_key,
        }
        payload = {
            "model": self._parent._config.model,
            "messages": messages,
            "stream": False,
            "temperature": DEFAULT_LLM_TEMPERATURE,
            "top_p": 1.0,
            "max_tokens": DEFAULT_LLM_MAX_TOKENS,
        }

        retryable = True
        try:
            response = await self._parent._client.post(
                url,
                headers=headers,
                json=payload,
                timeout=httpx.Timeout(self._conn_options.timeout),
            )
            retryable = False
            if response.status_code >= 400:
                self._raise_api_error(response)

            data = response.json()
            if os.getenv("DEBUG_SARVAM_RAW") == "1":
                print("RAW API RESPONSE:", data, flush=True)
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            text = self._extract_text(message)
            tool_calls = []
            for tool_call in message.get("tool_calls") or []:
                function = tool_call.get("function") or {}
                tool_calls.append(
                    llm.FunctionToolCall(
                        name=function.get("name", ""),
                        arguments=function.get("arguments", ""),
                        call_id=tool_call.get("id", ""),
                    )
                )

            response_id = data.get("id") or "sarvam-response"
            if not text and not tool_calls:
                print(
                    "SARVAM LLM returned no speakable text; raw keys="
                    f"{list(message.keys())}",
                    flush=True,
                )
            if text or tool_calls:
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=response_id,
                        delta=llm.ChoiceDelta(
                            role="assistant",
                            content=text or None,
                            tool_calls=tool_calls,
                        ),
                    )
                )

            usage = data.get("usage") or {}
            if usage:
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=response_id,
                        usage=llm.CompletionUsage(
                            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                            total_tokens=int(usage.get("total_tokens", 0) or 0),
                        ),
                    )
                )

        except httpx.TimeoutException as exc:
            raise agents.APITimeoutError(retryable=retryable) from exc
        except httpx.HTTPStatusError as exc:
            self._raise_api_error(exc.response)
        except agents.APIError:
            raise
        except Exception as exc:
            raise agents.APIConnectionError(retryable=retryable) from exc

    def _raise_api_error(self, response: httpx.Response) -> None:
        retryable = response.status_code >= 500 or response.status_code == 429
        request_id = None
        body: object = None
        message = response.text or "Sarvam API request failed"
        try:
            body = response.json()
            if isinstance(body, dict):
                request_id = body.get("request_id")
                error_obj = body.get("error")
                if isinstance(error_obj, dict):
                    message = error_obj.get("message") or message
                elif body.get("message"):
                    message = body["message"]
        except Exception:
            pass
        raise agents.APIStatusError(
            message,
            status_code=response.status_code,
            request_id=request_id,
            body=body,
            retryable=retryable,
        )

    @staticmethod
    def _extract_text(message: dict) -> str:
        # 1. Direct content
        content = message.get("content")

        if isinstance(content, str) and content.strip():
            return _normalize_llm_reply(content)

        # 2. List content (OpenAI style)
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    part = item.get("text") or item.get("content")
                    if isinstance(part, str):
                        parts.append(part)
            combined = "".join(parts).strip()
            if combined:
                return _normalize_llm_reply(combined)

        # 3. Check known Sarvam fields
        for key in ["output_text", "response", "text"]:
            value = message.get(key)
            if isinstance(value, str) and value.strip():
                return _normalize_llm_reply(value)

        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            final_reasoning = _final_answer_from_reasoning(reasoning)
            if final_reasoning:
                return _normalize_llm_reply(final_reasoning)

        # 5. Last fallback
        return ""


def _strip_think_blocks(text: str) -> str:
    cleaned = re.sub(r"(?is)<think>.*?</think>", "", text)
    cleaned = re.sub(r"(?is)</think>", "", cleaned)
    cleaned = re.sub(r"(?is)<think>", "", cleaned)
    cleaned = re.sub(r"(?i)^\s*(okay|well|so)[,:\s]+the user says[,:]?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)^\s*the user says[,:]?\s*", "", cleaned)
    return cleaned.strip()


def _extract_text_value(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                for key in ("text", "content", "value"):
                    part = item.get(key)
                    if isinstance(part, str):
                        parts.append(part)
                        break
        return "".join(parts).strip()
    if isinstance(value, dict):
        for key in ("text", "content", "value"):
            part = value.get(key)
            if isinstance(part, str):
                return part.strip()
    return ""


META_LINE_MARKERS = (
    "deconstruct the user's request",
    "brainstorming",
    "structuring the answer",
    "drafting the content",
    "analyze the user's input",
    "identify the core components",
    "recall previous interactions",
    "formulate a response",
    "thinking",
    "reasoning",
    "reply in",
    "answer in",
    "current reply language",
    "first answer",
    "ensure the final answer",
    "if the user speaks",
    "you are a helpful voice ai assistant",
    "never transliterate",
    "do not add parenthetical translations",
)

LEADING_RECAP_RE = re.compile(
    r"(?i)^\s*(?:"
    r"reiterate the central idea|"
    r"the central idea is|"
    r"the key idea is|"
    r"in short|"
    r"simply put|"
    r"to put it simply|"
    r"to summarize|"
    r"summary"
    r")\s*:?\s*"
)

LEADING_LABEL_RE = re.compile(
    r"(?i)^\s*(?:\*{1,2}\s*)?"
    r"(conclusion|final answer|answer|result|economic|economy|agriculture|water resources|society|challenges)"
    r"\s*(?:\*{1,2}\s*)?:?\s*"
)


def _strip_markdown(text: str) -> str:
    text = re.sub(r"(?is)<think>.*?</think>", "", text)
    text = re.sub(r"(?is)</think>", "", text)
    text = re.sub(r"(?is)<think>", "", text)
    text = re.sub(r"(?m)^\s*[\*\-\•]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+\.\s+", "", text)
    text = re.sub(r"(?m)^\s*#+\s+", "", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^\s*[\s\"“”'`]+", "", text)
    text = re.sub(r"[\s\"“”'`]+$", "", text)
    text = LEADING_LABEL_RE.sub("", text)
    text = re.sub(r"^\s*[\s:,-]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_reasoning_line(line: str) -> bool:
    lowered = line.lower().strip()
    if not lowered:
        return True
    if lowered.startswith(("1.", "2.", "3.", "4.", "5.")):
        return True
    return any(marker in lowered for marker in META_LINE_MARKERS)


def _is_good_candidate(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower().strip()
    if lowered in {"yes", "no", "maybe"}:
        return True
    if len(text.split()) < 4:
        return False
    if text.endswith((":", "-", "—", '"', "'")):
        return False
    if text.startswith(("**", "*", "-", "•")):
        return False
    if re.match(r"(?i)^[a-z][^:]{0,40}\s*:\s*$", text):
        return False
    if lowered.startswith(("its primary", "its main", "the main", "one of the", "another key")):
        return False
    if lowered.startswith(("reiterate the central idea", "the central idea is", "the key idea is")):
        return False
    if lowered.startswith(("reply in", "answer in", "current reply language", "first answer", "if the user speaks")):
        return False
    if any(marker in lowered for marker in META_LINE_MARKERS):
        return False
    return True


def _normalize_answer(text: str) -> str:
    text = _strip_markdown(text)
    text = LEADING_RECAP_RE.sub("", text)
    text = re.sub(r"(?i)^\s*(conclusion|final answer|answer|result)\s*:?\s*", "", text)
    text = re.sub(r"\s*:\s*", ": ", text, count=1) if ":" in text else text
    text = re.sub(r"[,\s]+$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _final_answer_from_reasoning(reasoning: str) -> str:
    cleaned_reasoning = _strip_markdown(reasoning)
    if not cleaned_reasoning:
        return ""

    sentence_candidates = re.split(r"(?<=[.!?])\s+|\n+", cleaned_reasoning)
    for candidate in reversed(sentence_candidates):
        candidate = _normalize_answer(candidate)
        if _is_good_candidate(candidate):
            return candidate

    lines = [line.strip() for line in reasoning.splitlines() if line.strip()]
    for line in reversed(lines):
        if _is_reasoning_line(line):
            continue
        candidate = _normalize_answer(line)
        if _is_good_candidate(candidate):
            return candidate

    return _normalize_answer(reasoning)


def _looks_like_meta_text(text: str) -> bool:
    lowered = text.lower().strip()
    meta_markers = (
        "answer the user",
        "return only the final answer",
        "never mention instructions",
        "do not include any <think>",
        "you are a helpful voice ai assistant",
        "the user says",
        "reply in",
        "answer in",
        "current reply language",
        "first answer",
        "if the user speaks",
        "never transliterate",
    )
    return any(marker in lowered for marker in meta_markers)


def _is_speakable_text(text: str) -> bool:
    text = _strip_think_blocks(text).strip()
    if not text:
        return False
    if _looks_like_meta_text(text):
        return False
    return True


def _normalize_llm_reply(text: str) -> str:
    cleaned = _strip_markdown(text)
    cleaned = re.sub(
        r"(?i)^\s*(okay|well|so|sure|certainly|of course|yes)[,:\s]+",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?i)^\s*(here(?:'s| is)|the answer is|final answer(?: is)?|response(?: is)?)[,:\s]+",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?i)^\s*(assistant|ai|bot|model)[,:]\s*", "", cleaned)

    cut_markers = (
        "answer the user",
        "return only the final answer",
        "never mention instructions",
        "do not include any <think>",
        "you are a helpful voice ai assistant",
        "the user says",
        "reasoning",
        "hidden thoughts",
        "policy",
        "instruction",
        "reply in",
        "answer in",
        "current reply language",
        "first answer",
        "if the user speaks",
    )
    lowered = cleaned.lower()
    cut_at = None
    for marker in cut_markers:
        idx = lowered.find(marker)
        if idx != -1 and (cut_at is None or idx < cut_at):
            cut_at = idx
    if cut_at is not None:
        cleaned = cleaned[:cut_at].rstrip(" ,;:-")

    sentence_parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    kept_parts: list[str] = []
    for part in sentence_parts:
        candidate = part.strip()
        if not candidate:
            continue
        lowered = candidate.lower()
        if any(marker in lowered for marker in (
            "answer the user",
            "return only the final answer",
            "never mention instructions",
            "do not include any <think>",
            "you are a helpful voice ai assistant",
            "the user says",
            "reasoning",
            "hidden thoughts",
            "policy",
            "instruction",
            "reply in",
            "answer in",
            "current reply language",
            "first answer",
            "if the user speaks",
        )):
            continue
        kept_parts.append(candidate)

    cleaned = " ".join(kept_parts) if kept_parts else cleaned
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class SarvamLLM(llm.LLM):
    def __init__(self, *, model: str, api_key: str, base_url: str = "https://api.sarvam.ai/v1"):
        super().__init__()
        self._config = _SarvamLLMConfig(model=model, api_key=api_key, base_url=base_url)
        self._client = httpx.AsyncClient(
            follow_redirects=True,
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=50, keepalive_expiry=120),
        )

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def provider(self) -> str:
        return "sarvam"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list | None = None,
        conn_options=agents.DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls=agents.NOT_GIVEN,
        tool_choice=agents.NOT_GIVEN,
        extra_kwargs=agents.NOT_GIVEN,
    ) -> llm.LLMStream:
        return _SarvamChatStream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _build_stt():
    if DEFAULT_STT_MODEL.startswith("sarvam/"):
        if sarvam is None:
            raise RuntimeError(
                "Sarvam STT plugin is not installed. Add livekit-agents[sarvam] to your dependencies "
                "and sync packages again."
            )
        return sarvam.STT(
            language="unknown",
            model="saaras:v3",
            api_key=DEFAULT_SARVAM_API_KEY,
        )

    raise ValueError("Unsupported STT_MODEL. Use 'sarvam/saaras:v3'.")


def _build_llm():
    if not DEFAULT_SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is not set. Add it to your .env file for Sarvam LLM."
        )
    return SarvamLLM(
        model=DEFAULT_LLM_MODEL,
        api_key=DEFAULT_SARVAM_API_KEY,
    )


def _build_tts(on_first_audio=None):
    if not DEFAULT_SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set. Add it to your .env file for Sarvam TTS.")

    return SanitizedSarvamTTS(
        _SarvamTTSConfig(
            api_key=DEFAULT_SARVAM_API_KEY,
            model=DEFAULT_TTS_MODEL,
            speaker=DEFAULT_TTS_VOICE,
            target_language_code=DEFAULT_TTS_LANGUAGE_CODE,
            pitch=0.0,
            pace=1.0,
            loudness=1.0,
            enable_preprocessing=True,
        ),
        on_first_audio=on_first_audio,
    )


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_INSTRUCTIONS)

    def _tts_language_code(self, language: str) -> str:
        return LANGUAGE_TO_TTS_CODE.get(language, "en-IN")

    def _stt_language_code(self, language: str) -> str:
        return LANGUAGE_TO_TTS_CODE.get(language, "en-IN")

    async def lock_language(self, session: AgentSession, language: str) -> None:
        if session.userdata.get("language_locked"):
            return

        session.userdata["preferred_language"] = language
        session.userdata["language_locked"] = True

        if session.stt is not None and hasattr(session.stt, "update_options"):
            session.stt.update_options(
                language=self._stt_language_code(language),
                model=session.stt.model,
            )

        if session.tts is not None and hasattr(session.tts, "update_options"):
            session.tts.update_options(target_language_code=self._tts_language_code(language))


server = AgentServer()


@server.rtc_session()
async def my_agent(ctx: agents.JobContext):
    assistant = Assistant()
    usage_collector = UsageCollector()
    turn_stats: dict[str, dict[str, float]] = {}
    printed_turns: set[str] = set()
    printed_overall_turns: set[str] = set()
    session_runtime: dict[str, AgentSession | None] = {"session": None}

    async def _log_usage() -> None:
        logger.info("Usage: %s", usage_collector.get_summary())

    ctx.add_shutdown_callback(_log_usage)

    def _active_turn_key() -> str | None:
        session = session_runtime["session"]
        if session is None:
            return None
        return session.userdata.get("active_turn_key")

    def _print_turn_summary(turn_key: str) -> None:
        stats = turn_stats.get(turn_key, {})
        if turn_key in printed_turns:
            return

        required = ("eou_ms", "stt_ms", "llm_ttft_ms", "tts_ttfb_ms")
        if any(key not in stats for key in required):
            return

        printed_turns.add(turn_key)
        total_ms = stats["eou_ms"] + stats["stt_ms"] + stats["llm_ttft_ms"] + stats["tts_ttfb_ms"]
        print(
            "Latency summary: "
            f"EOU={stats['eou_ms']:.0f} ms, "
            f"STT={stats['stt_ms']:.0f} ms, "
            f"LLM TTFT={stats['llm_ttft_ms']:.0f} ms, "
            f"LLM total={stats.get('llm_duration_ms', 0.0):.0f} ms, "
            f"TTS TTFB={stats['tts_ttfb_ms']:.0f} ms, "
            f"TTS total={stats.get('tts_duration_ms', 0.0):.0f} ms, "
            f"Total={total_ms:.0f} ms, "
            f"Flow={total_ms:.0f} ms",
            flush=True,
        )

    def _mark_first_audio() -> None:
        session = session_runtime["session"]
        if session is None:
            return

        turn_key = _active_turn_key()
        if turn_key is None:
            return

        stats = turn_stats.setdefault(str(turn_key), {})
        turn_started_at = session.userdata.get("turn_started_at")
        if turn_started_at is None:
            return

        if "wall_to_first_audio_ms" not in stats:
            stats["wall_to_first_audio_ms"] = (time.perf_counter() - turn_started_at) * 1000

        if turn_key not in printed_overall_turns:
            printed_overall_turns.add(turn_key)
            print(
                f"End-to-end TTFT: {stats['wall_to_first_audio_ms']:.0f} ms "
                f"(turn={turn_key})",
                flush=True,
            )
        _print_turn_summary(turn_key)

    session = AgentSession(
        stt=_build_stt(),
        llm=_build_llm(),
        tts=_build_tts(on_first_audio=_mark_first_audio),
        min_endpointing_delay=DEFAULT_MIN_ENDPOINTING_DELAY,
        max_endpointing_delay=DEFAULT_MAX_ENDPOINTING_DELAY,
        min_consecutive_speech_delay=DEFAULT_MIN_CONSECUTIVE_SPEECH_DELAY,
        preemptive_generation=True,
        resume_false_interruption=True,
        false_interruption_timeout=DEFAULT_FALSE_INTERRUPTION_TIMEOUT,
    )
    session_runtime["session"] = session
    session.userdata = {
        "preferred_language": None,
        "language_locked": False,
        "turn_counter": 0,
        "active_turn_key": None,
        "turn_started_at": None,
    }

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: agents.MetricsCollectedEvent):
        log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

        turn_key = _active_turn_key() or getattr(ev.metrics, "speech_id", None)
        if turn_key is None:
            print(f"METRIC EVENT: {type(ev.metrics).__name__} (no turn key yet)", flush=True)
            return

        stats = turn_stats.setdefault(str(turn_key), {})
        print(f"METRIC EVENT: {type(ev.metrics).__name__} (turn={turn_key})", flush=True)

        if isinstance(ev.metrics, EOUMetrics):
            stats["eou_ms"] = ev.metrics.end_of_utterance_delay * 1000
            stats["stt_ms"] = ev.metrics.transcription_delay * 1000
            print(
                f"STT latency: {stats['stt_ms']:.0f} ms "
                f"(EOU={stats['eou_ms']:.0f} ms, turn={turn_key})",
                flush=True,
            )
        elif isinstance(ev.metrics, LLMMetrics):
            stats["llm_ttft_ms"] = ev.metrics.ttft * 1000
            stats["llm_duration_ms"] = ev.metrics.duration * 1000
            print(
                f"LLM TTFT: {stats['llm_ttft_ms']:.0f} ms "
                f"(LLM total={stats['llm_duration_ms']:.0f} ms, "
                f"tokens={ev.metrics.completion_tokens}, "
                f"tps={ev.metrics.tokens_per_second:.2f}, "
                f"turn={turn_key})",
                flush=True,
            )
        elif isinstance(ev.metrics, TTSMetrics):
            stats["tts_ttfb_ms"] = ev.metrics.ttfb * 1000
            stats["tts_duration_ms"] = ev.metrics.duration * 1000
            print(
                f"TTS TTFB: {stats['tts_ttfb_ms']:.0f} ms "
                f"(TTS total={stats['tts_duration_ms']:.0f} ms, "
                f"audio={ev.metrics.audio_duration:.2f}s, "
                f"turn={turn_key})",
                flush=True,
            )

        _print_turn_summary(str(turn_key))

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(ev: agents.UserInputTranscribedEvent):
        if not ev.transcript:
            return

        if not ev.is_final:
            return

        detected_language = _detect_language(ev.transcript, ev.language)
        session.userdata["turn_counter"] = int(session.userdata.get("turn_counter", 0)) + 1
        session.userdata["active_turn_key"] = f"turn_{session.userdata['turn_counter']}"
        session.userdata["turn_started_at"] = time.perf_counter()
        print(
            f"TURN START: {session.userdata['active_turn_key']} "
            f"(transcript={ev.transcript!r}, language={detected_language})",
            flush=True,
        )

        if session.userdata.get("language_locked"):
            return

        async def _lock_first_language() -> None:
            await assistant.lock_language(session, detected_language)
            print(f"LANGUAGE LOCKED: {detected_language}", flush=True)

        asyncio.create_task(_lock_first_language())

    await session.start(
        room=ctx.room,
        agent=assistant,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=None,
            ),
        ),
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
