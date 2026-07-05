import asyncio
import os
import re
import sys
import logging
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
from livekit.agents import AgentServer, AgentSession, Agent, room_io
from livekit.agents.metrics import (
    UsageCollector,
    log_metrics,
    EOUMetrics,
    LLMMetrics,
    TTSMetrics,
)
from livekit.plugins import silero

try:
    from livekit.plugins import sarvam
except ImportError:
    sarvam = None

from user import SarvamLLM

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

SYSTEM_INSTRUCTIONS = (
    "You are a helpful voice AI assistant. "
    "Always answer the user's question directly and helpfully. "
    "Follow the user's language exactly. "
    "Supported languages are English, Tamil, Hindi, and Telugu. "
    "Do not switch languages unless the user switches languages. "
    "Do not mix multiple languages in one reply. "
    "If the user speaks Tamil, reply only in Tamil script. "
    "If the user speaks Telugu, reply only in Telugu script. "
    "If the user speaks Hindi, reply only in Devanagari script. "
    "If the user speaks English, reply only in English. "
    "Keep responses short, natural, and voice-friendly. "
    "Do not include translations or explanations about language choice. "
    "If the user speaks Tamil or Telugu in romanized text, still reply in native script only. "
    "Never ignore what the user asked. "
    "If Tamil is detected, switch immediately and do not fall back to English filler words."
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
    "konjam",
    "enna",
    "ennoda",
    "ennaku",
    "eppadi",
    "epdi",
    "epdi irukeenga",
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


def _turn_instructions(language: str) -> str:
    rules = {
        "English": (
            "Reply in English only.",
            "Answer the question directly before anything else.",
            "Example: Hello. How can I help you?",
        ),
        "Tamil": (
            "Reply in Tamil script only.",
            "Answer the question directly before anything else.",
            "Do not include Latin letters, transliteration, or English translation.",
            "Example: வணக்கம். நான் உங்களுக்கு எப்படி உதவி செய்யலாம்?",
        ),
        "Telugu": (
            "Reply in Telugu script only.",
            "Answer the question directly before anything else.",
            "Do not include Latin letters, transliteration, or English translation.",
            "Example: నమస్కారం. నేను మీకు ఎలా సహాయం చేయగలను?",
        ),
        "Hindi": (
            "Reply in Devanagari script only.",
            "Answer the question directly before anything else.",
            "Do not include Latin letters or English translation.",
            "Example: नमस्ते. मैं आपकी कैसे मदद कर सकता हूँ?",
        ),
    }
    values = rules.get(language, rules["English"])
    primary_rule, extra_rule, example = values[:3]
    return "\n".join(
        [
            "You are a helpful voice AI assistant.",
            "",
            f"Current reply language: {language}.",
            primary_rule,
            extra_rule,
            "First answer the user's question fully, then keep the final response in the target language.",
            "Do not add parenthetical translations, examples, or mixed-language text.",
            "Ensure the final answer is 100% native script for the target language.",
            example,
            "If the user speaks Tamil, answer only in Tamil script.",
            "If the user speaks Telugu, answer only in Telugu script.",
            "If the user speaks Hindi, answer only in Devanagari script.",
            "If the user speaks English, answer only in English.",
            "Never transliterate Tamil or Telugu into Latin letters.",
        ]
    )


def _sanitize_tts_text(text: str, language: str) -> str:
    if language == "English":
        return text.strip()

    ranges = LANGUAGE_TO_SCRIPT_RANGES.get(language)
    if not ranges:
        return text.strip()

    pieces: list[str] = []
    for ch in text:
        codepoint = ord(ch)
        if ch.isspace():
            pieces.append(" ")
            continue
        if ch in "।.!?,;:-'\"()":
            pieces.append(ch)
            continue
        if any(start <= codepoint <= end for start, end in ranges):
            pieces.append(ch)

    cleaned = re.sub(r"\s+", " ", "".join(pieces)).strip()
    if cleaned:
        return cleaned

    return text.strip()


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
        return self._inner_stream.push_text(
            _sanitize_tts_text(text, self._language_getter())
        )

    def flush(self):
        return self._inner_stream.flush()

    def end_input(self):
        return self._inner_stream.end_input()

    async def aclose(self):
        return await self._inner_stream.aclose()


class SanitizedSarvamTTS:
    def __init__(self, inner_tts, on_first_audio=None):
        self._inner_tts = inner_tts
        self._language = DEFAULT_TTS_LANGUAGE_CODE
        self._on_first_audio = on_first_audio

    @property
    def capabilities(self):
        return self._inner_tts.capabilities

    @property
    def sample_rate(self):
        return self._inner_tts.sample_rate

    @property
    def num_channels(self):
        return self._inner_tts.num_channels

    @property
    def provider(self):
        return self._inner_tts.provider

    @property
    def model(self):
        return self._inner_tts.model

    def update_options(self, **kwargs):
        target_language_code = kwargs.get("target_language_code")
        if target_language_code:
            self._language = target_language_code
            print(f"TTS SWITCHING TO: {target_language_code}", flush=True)
        # Propagate every option change to the real Sarvam TTS instance.
        return self._inner_tts.update_options(**kwargs)

    def stream(self, *, conn_options):
        return _SanitizedSarvamStream(
            self._inner_tts.stream(conn_options=conn_options),
            lambda: self._current_language_name(),
            self._on_first_audio,
        )

    def synthesize(self, text: str, *, conn_options):
        return self._inner_tts.synthesize(
            _sanitize_tts_text(text, self._current_language_name()),
            conn_options=conn_options,
        )

    async def aclose(self):
        return await self._inner_tts.aclose()

    def _current_language_name(self) -> str:
        return {
            "en-IN": "English",
            "ta-IN": "Tamil",
            "te-IN": "Telugu",
            "hi-IN": "Hindi",
        }.get(self._language, "English")

    def __getattr__(self, name):
        return getattr(self._inner_tts, name)


def _build_stt():
    # Use Sarvam STT directly so transcription does not depend on LiveKit Inference quota.
    if DEFAULT_STT_MODEL.startswith("sarvam/"):
        if sarvam is None:
            raise RuntimeError(
                "Sarvam STT plugin is not installed. Add livekit-agents[sarvam] to your "
                "dependencies and run your dependency sync command again."
            )
        return sarvam.STT(
            language=os.getenv("SARVAM_STT_LANGUAGE", "unknown"),
            model="saaras:v3",
            api_key=DEFAULT_SARVAM_API_KEY,
        )

    raise ValueError(
        "Unsupported STT_MODEL. Use 'sarvam/saaras:v3'."
    )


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
    if sarvam is None:
        raise RuntimeError(
            "Sarvam plugin is not installed. Add livekit-agents[sarvam] to your dependencies "
            "and sync packages again."
        )
    if not DEFAULT_SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is not set. Add it to your .env file for Sarvam TTS."
        )
    tts_kwargs = {
        "api_key": DEFAULT_SARVAM_API_KEY,
        "model": DEFAULT_TTS_MODEL,
        "target_language_code": DEFAULT_TTS_LANGUAGE_CODE,
        "speaker": DEFAULT_TTS_VOICE,
        "pace": 1.0,
        "pitch": 0.0,
        "loudness": 1.0,
        "enable_preprocessing": True,
    }
    return SanitizedSarvamTTS(sarvam.TTS(**tts_kwargs), on_first_audio=on_first_audio)


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=SYSTEM_INSTRUCTIONS
        )

    def _tts_language_code(self, language: str) -> str:
        return LANGUAGE_TO_TTS_CODE.get(language, "en-IN")

    async def apply_language(self, language: str) -> None:
        if self.tts is not None and hasattr(self.tts, "update_options"):
            self.tts.update_options(target_language_code=self._tts_language_code(language))
        await self.update_instructions(_turn_instructions(language))
        self.session.userdata["reply_language"] = language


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
        total_ms = (
            stats["eou_ms"]
            + stats["stt_ms"]
            + stats["llm_ttft_ms"]
            + stats["tts_ttfb_ms"]
        )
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
            stats["wall_to_first_audio_ms"] = (
                time.perf_counter() - turn_started_at
            ) * 1000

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
        vad=silero.VAD.load(
            min_speech_duration=DEFAULT_MIN_SPEECH_DURATION,
            min_silence_duration=DEFAULT_MIN_SILENCE_DURATION,
        ),
        min_endpointing_delay=DEFAULT_MIN_ENDPOINTING_DELAY,
        max_endpointing_delay=DEFAULT_MAX_ENDPOINTING_DELAY,
        min_consecutive_speech_delay=DEFAULT_MIN_CONSECUTIVE_SPEECH_DELAY,
        preemptive_generation=True,
        resume_false_interruption=True,
        false_interruption_timeout=DEFAULT_FALSE_INTERRUPTION_TIMEOUT,
    )
    session_runtime["session"] = session
    session.userdata = {"reply_language": "English"}
    session.userdata["turn_counter"] = 0
    session.userdata["active_turn_key"] = None
    session.userdata["turn_started_at"] = None

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: agents.MetricsCollectedEvent):
        log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

        turn_key = _active_turn_key() or getattr(ev.metrics, "speech_id", None)
        if turn_key is None:
            print(
                f"METRIC EVENT: {type(ev.metrics).__name__} (no turn key yet)",
                flush=True,
            )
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

        if ev.is_final:
            session.userdata["turn_counter"] = int(session.userdata.get("turn_counter", 0)) + 1
            session.userdata["active_turn_key"] = f"turn_{session.userdata['turn_counter']}"
            session.userdata["turn_started_at"] = time.perf_counter()
            print(
                f"TURN START: {session.userdata['active_turn_key']} "
                f"(transcript={ev.transcript!r})",
                flush=True,
            )

        detected_language = _detect_language(ev.transcript, ev.language)
        current_language = session.userdata.get("reply_language", "English")
        if detected_language == current_language:
            return

        # English is allowed to wait for the final transcript to avoid false positives.
        # Non-English languages should switch as soon as we have a strong signal.
        if detected_language == "English" and not ev.is_final:
            return

        session.userdata["reply_language"] = detected_language

        async def _switch_language() -> None:
            await assistant.apply_language(detected_language)
            session.interrupt()

        asyncio.create_task(_switch_language())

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
