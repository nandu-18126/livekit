import asyncio
import logging
import os
import re
import sys

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, room_io, stt as lk_stt
from livekit.agents.metrics import (
    EOUMetrics,
    LLMMetrics,
    STTMetrics,
    TTSMetrics,
    UsageCollector,
    log_metrics,
)
from livekit.plugins import silero

try:
    from livekit.plugins import deepgram
except ImportError:
    deepgram = None

try:
    from livekit.plugins import openai as openai_plugin
except ImportError:
    openai_plugin = None

try:
    from livekit.plugins import cartesia
except ImportError:
    cartesia = None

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

logger = logging.getLogger("livekit-voice-agent")

DEFAULT_STT_MODEL = os.getenv("STT_MODEL", "deepgram/nova-3:multi?interim_results=true")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")
DEFAULT_TTS_MODEL = os.getenv("TTS_MODEL", "sonic-3")
DEFAULT_TTS_VOICE = os.getenv("CARTESIA_VOICE", "e8e5fffb-252c-436d-b842-8879b84445b6")

BASE_INSTRUCTIONS = """
You are a real-time multilingual voice assistant.

Rules:
- Always reply in the same language and script as the user's last message.
- If the user speaks English, reply in English.
- If the user speaks Tamil, reply in Tamil using Tamil script.
- If the user speaks Telugu, reply in Telugu using Telugu script.
- If the user speaks Hindi, reply in Hindi using Devanagari script.
- Do not translate unless asked.
- Follow this priority when the input is mixed or unclear: English, then Tamil, then Telugu, then Hindi.
- If the user suddenly switches languages, switch immediately on the very next reply.
- Keep responses very short, ideally 1 sentence and at most 2.
- Speak naturally like a human conversation.
- Start responding quickly and avoid long thinking.
- Prefer simple words and short sentences.
- For Telugu, always use Telugu script and natural Telugu wording, never English transliteration.
- If the user mixes Telugu with English, still answer mainly in Telugu unless they clearly switch languages.
""".strip()


def _format_ms(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "n/a"
    return f"{seconds * 1000:.0f} ms"


def _contains_script(text: str, start: int, end: int) -> bool:
    return any(start <= ord(ch) <= end for ch in text)


def _contains_word(text: str, word: str) -> bool:
    return f" {word} " in f" {text.lower()} "


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\u0900-\u0dff]+", " ", text.lower()).strip()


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
    "thankyou",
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
    "naanu",
    "naanum",
    "enaku",
    "ennaku",
    "unga",
    "neenga",
    "ungal",
    "ungaluku",
    "unakku",
    "irukku",
    "iruke",
    "irukka",
    "irukiren",
    "nalla",
    "nallaa",
    "irukken",
    "iruka",
    "irukinga",
    "romba",
    "konjam",
    "enna",
    "yenna",
    "eppadi",
    "epdi",
    "epadi",
    "eppidi",
    "enga",
    "ingae",
    "inga",
    "anga",
    "idhu",
    "adhu",
    "illai",
    "illa",
    "illainga",
    "sari",
    "seri",
    "paarunga",
    "sollunga",
    "sollu",
    "pannunga",
    "pannura",
    "panniten",
    "pannuren",
    "mudiyuma",
    "ennaachu",
    "ennaa",
    "yen",
    "yenna",
    "theriyala",
    "theriyaadhu",
    "koodaadhu",
    "appo",
    "apdi",
    "ipo",
    "ippo",
    "ippa",
    "seriyaa",
    "ama",
    "aama",
    "aamaam",
    "saaptiya",
    "saapidu",
    "saaptu",
    "romba",
    "pa",
    "da",
)


def _score_language(text: str, hints: tuple[str, ...], extra_phrases: tuple[str, ...] = ()) -> int:
    normalized = _normalize_text(text)
    score = 0
    tokens = set(normalized.split())

    for hint in hints:
        if hint in tokens:
            score += 2

    for phrase in extra_phrases:
        if phrase in normalized:
            score += 1

    return score


def _looks_like_romanized_telugu(text: str) -> bool:
    normalized = _normalize_text(text)
    score = _score_language(
        text,
        TELUGU_HINT_WORDS,
        extra_phrases=(
            "chala bagundi",
            "nenu unnanu",
            "emi chestunnavu",
            "ela unnaru",
            "enduku",
            "naku",
            "mee peru",
            "cheppandi",
            "ippudu",
        ),
    )
    if score >= 2:
        return True
    if score >= 1 and any(part in normalized for part in ("nenu", "naku", "nuvvu", "meeku", "andi", "cheppu")):
        return True
    return False


def _looks_like_romanized_tamil(text: str) -> bool:
    normalized = _normalize_text(text)
    score = _score_language(
        text,
        TAMIL_HINT_WORDS,
        extra_phrases=(
            "vanakkam saaptiya",
            "naan nalla irukken",
            "romba nallaa",
            "enna pannura",
            "epdi irukeenga",
            "sollunga",
            "theriyala",
            "enakku",
            "unga peru",
            "saptiya",
            "irukkeenga",
        ),
    )
    if score >= 2:
        return True
    if score >= 1 and any(part in normalized for part in ("naan", "enakku", "unga", "neenga", "romba", "vanakkam", "sollu")):
        return True
    return False


def _detect_reply_language(
    text: str | None,
    transcript_language: str | None,
) -> str:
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
    if lang.startswith("en"):
        return "English"
    if lang.startswith("ta"):
        return "Tamil"
    if lang.startswith("te"):
        return "Telugu"
    if lang.startswith("hi"):
        return "Hindi"

    return "English"


def _detect_language_from_transcript(
    text: str | None,
    transcript_language: str | None,
) -> str:
    return _detect_reply_language(text, transcript_language)


def _detect_language_from_alternatives(alternatives) -> str:
    for alt in alternatives:
        language = _detect_reply_language(getattr(alt, "text", None), getattr(alt, "language", None))
        if language != "English":
            return language
    if alternatives:
        first = alternatives[0]
        return _detect_reply_language(getattr(first, "text", None), getattr(first, "language", None))
    return "English"


def _turn_instructions(language: str) -> str:
    return (
        f"{BASE_INSTRUCTIONS}\n\n"
        f"Current turn language: {language}.\n"
        f"Reply only in {language}."
    )


def _parse_stt_model_spec(spec: str) -> tuple[str, str, bool]:
    """
    Accept an inference-style spec like `deepgram/nova-3:multi?interim_results=true`
    and map it to the direct Deepgram plugin options.
    """

    model_part, _, query = spec.partition("?")
    provider_model, _, language = model_part.partition(":")
    model_name = provider_model.split("/", 1)[-1]

    interim_results = True
    for item in query.split("&"):
        if not item:
            continue
        key, _, value = item.partition("=")
        if key == "interim_results":
            interim_results = value.lower() in {"1", "true", "yes", "on"}

    return model_name, (language or "multi"), interim_results


def _build_stt():
    if deepgram is None:
        raise RuntimeError(
            "Deepgram STT plugin is not installed. Add livekit-agents[deepgram] to your "
            "dependencies and sync packages again."
        )

    if DEFAULT_STT_MODEL.startswith("assemblyai/"):
        raise ValueError(
            "lan.py is configured for Deepgram STT. Set STT_MODEL to deepgram/nova-3."
        )

    model_name, language, interim_results = _parse_stt_model_spec(DEFAULT_STT_MODEL)
    if language == "multi":
        # Deepgram streaming STT does not support auto language detection in this plugin.
        # Use a valid default streaming language and keep reply-language switching at the
        # assistant layer.
        language = os.getenv("STT_LANGUAGE", "en-US")
    return deepgram.STT(
        model=model_name,
        language=language,
        detect_language=False,
        interim_results=interim_results,
    )


def _build_llm():
    if openai_plugin is None:
        raise RuntimeError(
            "OpenAI plugin is not installed. Add livekit-agents[openai] to your dependencies "
            "and sync packages again."
        )
    return openai_plugin.responses.LLM(model=DEFAULT_LLM_MODEL)


def _build_tts():
    if cartesia is None:
        raise RuntimeError(
            "Cartesia plugin is not installed. Add livekit-agents[cartesia] to your dependencies "
            "and sync packages again."
        )
    return cartesia.TTS(model=DEFAULT_TTS_MODEL, voice=DEFAULT_TTS_VOICE, word_timestamps=False)


class Assistant(Agent):
    def __init__(self, *, tts_engine=None) -> None:
        super().__init__(
            instructions=BASE_INSTRUCTIONS,
            tts=tts_engine,
        )

    def _tts_language_code(self, language: str) -> str | None:
        return {
            "English": "en",
            "Tamil": None,
            "Telugu": None,
            "Hindi": None,
        }.get(language)

    async def _apply_language(self, language: str) -> None:
        await self.update_instructions(_turn_instructions(language))

        if self.tts is not None and hasattr(self.tts, "update_options"):
            language_code = self._tts_language_code(language)
            if language_code:
                self.tts.update_options(language=language_code)

        self.session.userdata["reply_language"] = language

    async def _handle_transcript_language(self, transcript: str | None, transcript_language: str | None) -> None:
        current_language = self.session.userdata.get("reply_language", "English")
        language = _detect_language_from_transcript(transcript, transcript_language)
        if language != current_language:
            await self._apply_language(language)
            self.session.interrupt()

    async def _handle_alternative_language(self, alternatives) -> None:
        current_language = self.session.userdata.get("reply_language", "English")
        language = _detect_language_from_alternatives(alternatives)
        if language != current_language:
            await self._apply_language(language)
            self.session.interrupt()

    async def on_user_turn_completed(self, turn_ctx, new_message):
        userdata = self.session.userdata
        language = userdata.get("reply_language", "English")
        await self.update_instructions(_turn_instructions(language))


server = AgentServer()


@server.rtc_session()
async def my_agent(ctx: agents.JobContext):
    tts_engine = _build_tts()
    assistant = Assistant(tts_engine=tts_engine)
    session = AgentSession(
        stt=_build_stt(),
        llm=_build_llm(),
        tts=tts_engine,
        vad=silero.VAD.load(
            min_speech_duration=0.1,
            min_silence_duration=0.2,
        ),
        preemptive_generation=True,
        resume_false_interruption=True,
        false_interruption_timeout=1.0,
    )

    session.userdata = {"reply_language": "English"}

    usage_collector = UsageCollector()

    async def _log_usage() -> None:
        logger.info("Usage: %s", usage_collector.get_summary())

    ctx.add_shutdown_callback(_log_usage)

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: agents.MetricsCollectedEvent):
        log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

        if isinstance(ev.metrics, STTMetrics):
            print(
                f"STT latency: {_format_ms(ev.metrics.duration)} "
                f"(audio={ev.metrics.audio_duration:.2f}s, streamed={ev.metrics.streamed})"
            )
        elif isinstance(ev.metrics, LLMMetrics):
            print(
                f"LLM TTFT: {_format_ms(ev.metrics.ttft)} "
                f"(tokens={ev.metrics.completion_tokens}, "
                f"tps={ev.metrics.tokens_per_second:.2f})"
            )
        elif isinstance(ev.metrics, TTSMetrics):
            print(
                f"TTS TTFB: {_format_ms(ev.metrics.ttfb)} "
                f"(audio={ev.metrics.audio_duration:.2f}s, streamed={ev.metrics.streamed})"
            )
        elif isinstance(ev.metrics, EOUMetrics):
            print(
                f"Speech-to-text delay: {_format_ms(ev.metrics.transcription_delay)} "
                f"(end_of_utterance={_format_ms(ev.metrics.end_of_utterance_delay)})"
            )

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(ev: agents.UserInputTranscribedEvent):
        if not ev.transcript:
            return
        session.userdata["last_transcript"] = ev.transcript
        session.userdata["last_language"] = ev.language
        if ev.is_final:
            asyncio.create_task(assistant._handle_transcript_language(ev.transcript, ev.language))
            print(f"Detected language: {session.userdata.get('reply_language', 'English')}")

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
        instructions="Say hello briefly in the user's language and ask how you can help in one short sentence."
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("console")

    agents.cli.run_app(server)
