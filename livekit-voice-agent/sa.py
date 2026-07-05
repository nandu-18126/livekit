import asyncio
import base64
import io
import logging
import os
import re
import sys
import time
from dataclasses import dataclass

import av
import httpx
from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, llm, room_io, tts
from livekit.agents.metrics import EOUMetrics, LLMMetrics, TTSMetrics, UsageCollector, log_metrics

try:
    from livekit.plugins import sarvam
except ImportError:
    sarvam = None

load_dotenv()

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

logger = logging.getLogger("livekit-sarvam-agent")
logging.basicConfig(level=logging.INFO)

DEFAULT_SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()
DEFAULT_STT_MODEL = os.getenv("STT_MODEL", "sarvam/saaras:v3")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "sarvam-30b")
DEFAULT_TTS_MODEL = os.getenv("TTS_MODEL", "bulbul:v3")
DEFAULT_TTS_LANGUAGE_CODE = os.getenv("SARVAM_LANGUAGE_CODE", "en-IN")
DEFAULT_TTS_VOICE = os.getenv("SARVAM_SPEAKER", "shubh")
DEFAULT_LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
DEFAULT_LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "200"))
DEFAULT_LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")
DEFAULT_MIN_ENDPOINTING_DELAY = float(os.getenv("MIN_ENDPOINTING_DELAY", "0.05"))
DEFAULT_MAX_ENDPOINTING_DELAY = float(os.getenv("MAX_ENDPOINTING_DELAY", "0.25"))
DEFAULT_MIN_CONSECUTIVE_SPEECH_DELAY = float(os.getenv("MIN_CONSECUTIVE_SPEECH_DELAY", "0.0"))
DEFAULT_FALSE_INTERRUPTION_TIMEOUT = float(os.getenv("FALSE_INTERRUPTION_TIMEOUT", "0.2"))

SYSTEM_INSTRUCTIONS = (
    "You are a realtime voice assistant. "
    "Reply with only the final spoken answer. "
    "Keep answers natural and conversational. "
    "Give enough detail to be helpful, but stay concise. "
    "Do not reveal reasoning. "
    "Do not write bullets unless the user explicitly asks. "
    "Prefer 2-3 sentences unless a shorter answer is better."
)

LANGUAGE_TO_TTS_CODE = {
    "English": "en-IN",
    "Hindi": "hi-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
}

TELUGU_HINT_WORDS = (
    "nenu", "meeru", "nuvvu", "naku", "naaku", "andi", "ledu", "emi",
    "ela", "enduku", "chala", "bagundi", "cheppu", "ippudu", "ikkada"
)

TAMIL_HINT_WORDS = (
    "vanakkam", "naan", "neenga", "unga", "enaku", "romba", "enna",
    "eppadi", "inga", "anga", "illai", "seri", "sollunga", "ippo"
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
    return score >= 2 or any(part in normalized for part in ("naan", "enaku", "unga", "neenga", "romba", "vanakkam"))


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
    return "English"


def _strip_think_blocks(text: str) -> str:
    cleaned = re.sub(r"(?is)<think>.*?</think>", "", text)
    cleaned = re.sub(r"(?is)</think>", "", cleaned)
    cleaned = re.sub(r"(?is)<think>", "", cleaned)
    cleaned = re.sub(r"(?i)^\s*(okay|well|so|sure)[,:\s]+the user says[,:]?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)^\s*the user says[,:]?\s*", "", cleaned)
    return cleaned.strip()


def _looks_like_meta_text(text: str) -> bool:
    lowered = text.lower().strip()
    meta_markers = (
        "answer the user",
        "answer the user's",
        "return only the final answer",
        "never mention instructions",
        "do not include any <think>",
        "you are a helpful voice ai assistant",
        "you are a realtime voice assistant",
        "the user says",
        "reasoning",
        "hidden thoughts",
        "policy",
        "instruction",
        "system prompt",
        "system instructions",
        "thinking:",
        "analysis:",
        "final answer:",
    )
    return any(marker in lowered for marker in meta_markers)


def _normalize_llm_reply(text: str) -> str:
    cleaned = _strip_think_blocks(text).strip()
    if not cleaned:
        return ""

    cleaned = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[\*\-\•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*\d+\.\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^#+\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"(?i)^\s*(okay|well|so|sure|certainly|of course|yes)[,:\s]+", "", cleaned)
    cleaned = re.sub(r"(?i)^\s*(here(?:'s| is)|the answer is|final answer(?: is)?|response(?: is)?)[,:\s]+", "", cleaned)
    cleaned = re.sub(r"(?i)^\s*(assistant|ai|bot|model)[,:]\s*", "", cleaned)

    cut_markers = (
        "answer the user",
        "answer the user's",
        "return only the final answer",
        "never mention instructions",
        "do not include any <think>",
        "you are a helpful voice ai assistant",
        "you are a realtime voice assistant",
        "the user says",
        "reasoning",
        "hidden thoughts",
        "policy",
        "instruction",
        "system prompt",
        "system instructions",
        "thinking:",
        "analysis:",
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
        if _looks_like_meta_text(candidate):
            continue
        kept_parts.append(candidate)

    cleaned = " ".join(kept_parts).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    if len(cleaned) > 280:
        split = re.split(r"(?<=[.!?])\s+", cleaned)
        short = []
        total = 0
        for s in split:
            if total + len(s) > 220 and short:
                break
            short.append(s)
            total += len(s) + 1
        cleaned = " ".join(short).strip()

    return cleaned


def _is_speakable_text(text: str) -> bool:
    text = _strip_think_blocks(text).strip()
    if not text:
        return False
    if _looks_like_meta_text(text):
        return False
    if len(text) < 2:
        return False
    return True


def _sanitize_tts_text(text: str) -> str:
    text = _strip_think_blocks(text).strip()
    if not text:
        return ""
    cleaned = re.sub(r"[^\w\s\u0900-\u0dff.,!?;:'\"()\-\u0964]", "", text, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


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
        if kwargs.get("target_language_code"):
            self._config.target_language_code = kwargs["target_language_code"]
        if kwargs.get("model"):
            self._config.model = kwargs["model"]
        if kwargs.get("speaker"):
            self._config.speaker = kwargs["speaker"]
        if kwargs.get("pitch") is not None:
            self._config.pitch = kwargs["pitch"]
        if kwargs.get("pace") is not None:
            self._config.pace = kwargs["pace"]
        if kwargs.get("loudness") is not None:
            self._config.loudness = kwargs["loudness"]
        if kwargs.get("enable_preprocessing") is not None:
            self._config.enable_preprocessing = kwargs["enable_preprocessing"]

    def stream(self, *, conn_options):
        raise NotImplementedError("Use synthesize(); streaming disabled for this Sarvam TTS wrapper.")

    def synthesize(self, text: str, *, conn_options):
        sanitized = _sanitize_tts_text(text)
        return _SarvamRestChunkedStream(tts=self, input_text=sanitized, conn_options=conn_options)

    async def aclose(self):
        await self._rest_client.aclose()

    async def _run_rest_synthesis(self, text: str, output_emitter: tts.AudioEmitter) -> None:
        if not text:
            return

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
            self._config.base_url,
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(20.0, connect=10.0),
        )

        if response.status_code >= 400:
            raise agents.APIStatusError(
                response.text or "Sarvam TTS failed",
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
            raise agents.APIError("Sarvam TTS returned no audio.")

        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._config.speech_sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
            stream=False,
        )

        first = True
        for encoded_audio in audios:
            audio_bytes = base64.b64decode(encoded_audio)
            pcm_bytes = _decode_audio_blob_to_pcm(audio_bytes, self._config.speech_sample_rate)
            if pcm_bytes:
                output_emitter.push(pcm_bytes)
                if first and self._on_first_audio:
                    self._on_first_audio()
                    first = False


def _decode_audio_blob_to_pcm(audio_bytes: bytes, sample_rate: int) -> bytes:
    container = av.open(io.BytesIO(audio_bytes))
    try:
        if len(container.streams.audio) == 0:
            raise ValueError("No audio stream found.")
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
    def __init__(self, parent: "SarvamLLM", *, chat_ctx: llm.ChatContext, tools: list, conn_options) -> None:
        super().__init__(parent, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._parent = parent

    async def _run(self) -> None:
        messages, _ = self._chat_ctx.to_provider_format("openai")
        url = f"{self._parent._config.base_url.rstrip('/')}/chat/completions"

        headers = {
            "Content-Type": "application/json",
            "api-subscription-key": self._parent._config.api_key,
        }

        payload = {
            "model": self._parent._config.model,
            "messages": messages,
            "stream": False,
            "temperature": DEFAULT_LLM_TEMPERATURE,
            "top_p": 1.0,
            "max_tokens": DEFAULT_LLM_MAX_TOKENS,
            "reasoning_effort": DEFAULT_LLM_REASONING_EFFORT,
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

            response_id = data.get("id") or "sarvam-response"
            if text:
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=response_id,
                        delta=llm.ChoiceDelta(
                            role="assistant",
                            content=text,
                            tool_calls=[],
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
        except agents.APIError:
            raise
        except Exception as exc:
            raise agents.APIConnectionError(retryable=retryable) from exc

    def _raise_api_error(self, response: httpx.Response) -> None:
        retryable = response.status_code >= 500 or response.status_code == 429
        request_id = None
        body = None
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
        content = message.get("content")

        if isinstance(content, str) and content.strip():
            cleaned = _normalize_llm_reply(content)
            return cleaned if _is_speakable_text(cleaned) else ""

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
                cleaned = _normalize_llm_reply(combined)
                return cleaned if _is_speakable_text(cleaned) else ""

        for key in ("output_text", "response", "text"):
            value = message.get(key)
            if isinstance(value, str) and value.strip():
                cleaned = _normalize_llm_reply(value)
                return cleaned if _is_speakable_text(cleaned) else ""

        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            cleaned = _normalize_llm_reply(reasoning)
            if cleaned:
                return cleaned if _is_speakable_text(cleaned) else ""

        return ""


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
            raise RuntimeError("Install livekit-agents[sarvam] first.")
        return sarvam.STT(
            language="unknown",
            model="saaras:v3",
            api_key=DEFAULT_SARVAM_API_KEY,
        )
    raise ValueError("Unsupported STT model. Use sarvam/saaras:v3")


def _build_llm():
    if not DEFAULT_SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is missing.")
    return SarvamLLM(
        model=DEFAULT_LLM_MODEL,
        api_key=DEFAULT_SARVAM_API_KEY,
    )


def _build_tts(on_first_audio=None):
    if not DEFAULT_SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is missing.")
    tts_voice = DEFAULT_TTS_VOICE
    if DEFAULT_TTS_MODEL == "bulbul:v3" and tts_voice == "anushka":
        tts_voice = "shubh"
    return SanitizedSarvamTTS(
        _SarvamTTSConfig(
            api_key=DEFAULT_SARVAM_API_KEY,
            model=DEFAULT_TTS_MODEL,
            speaker=tts_voice,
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

    async def on_llm_output(self, session: AgentSession, track: object | None, text: str) -> None:
        if not text or not text.strip():
            return
        cleaned = _normalize_llm_reply(text)
        if not cleaned or not _is_speakable_text(cleaned):
            return
        if os.getenv("DEBUG_LLM_TEXT") == "1":
            print(f"SPEAKING: {cleaned!r}", flush=True)
        await session.say(cleaned)

    def _tts_language_code(self, language: str) -> str:
        return LANGUAGE_TO_TTS_CODE.get(language, "en-IN")

    async def lock_language(self, session: AgentSession, language: str) -> None:
        if session.userdata.get("language_locked"):
            return

        session.userdata["preferred_language"] = language
        session.userdata["language_locked"] = True

        if session.stt is not None and hasattr(session.stt, "update_options"):
            session.stt.update_options(language=self._tts_language_code(language), model=session.stt.model)

        if session.tts is not None and hasattr(session.tts, "update_options"):
            session.tts.update_options(target_language_code=self._tts_language_code(language))


server = AgentServer()


@server.rtc_session()
async def my_agent(ctx: agents.JobContext):
    usage_collector = UsageCollector()
    turn_stats: dict[str, dict[str, float]] = {}
    session_runtime: dict[str, AgentSession | None] = {"session": None}

    def _active_turn_key() -> str | None:
        session = session_runtime["session"]
        if session is None:
            return None
        return session.userdata.get("active_turn_key")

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
            print(f"End-to-end TTFT: {stats['wall_to_first_audio_ms']:.0f} ms (turn={turn_key})", flush=True)

    assistant = Assistant()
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
            return
        stats = turn_stats.setdefault(str(turn_key), {})

        if isinstance(ev.metrics, EOUMetrics):
            stats["eou_ms"] = ev.metrics.end_of_utterance_delay * 1000
            stats["stt_ms"] = ev.metrics.transcription_delay * 1000
        elif isinstance(ev.metrics, LLMMetrics):
            stats["llm_ttft_ms"] = ev.metrics.ttft * 1000
            stats["llm_duration_ms"] = ev.metrics.duration * 1000
        elif isinstance(ev.metrics, TTSMetrics):
            stats["tts_ttfb_ms"] = ev.metrics.ttfb * 1000
            stats["tts_duration_ms"] = ev.metrics.duration * 1000

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(ev: agents.UserInputTranscribedEvent):
        if not ev.transcript or not ev.is_final:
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

        if not session.userdata.get("language_locked"):
            async def _lock_first_language():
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

    await session.generate_reply(
        instructions="Greet the user briefly and ask how you can help."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
