from pathlib import Path
import logging
import os
import re

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    MetricsCollectedEvent,
    inference,
    room_io,
)
from livekit.agents.metrics import EOUMetrics, LLMMetrics, STTMetrics, TTSMetrics, UsageCollector, log_metrics
from livekit.agents.voice import UserInputTranscribedEvent
from livekit.plugins import deepgram, silero
from livekit.plugins.noise_cancellation import NC

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("x-agent")
logging.basicConfig(level=logging.INFO)
WER_REFERENCE = os.getenv("WER_REFERENCE", "").strip()

load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR / ".env.local", override=True)


def _normalize_for_wer(text: str) -> list[str]:
    normalized = re.sub(r"[^a-z0-9\u0900-\u0dff]+", " ", text.lower()).strip()
    return [token for token in normalized.split() if token]


def _word_error_rate(reference: str, hypothesis: str) -> float:
    ref_words = _normalize_for_wer(reference)
    hyp_words = _normalize_for_wer(hypothesis)

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    rows = len(ref_words) + 1
    cols = len(hyp_words) + 1
    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[-1][-1] / max(1, len(ref_words))


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a helpful voice AI assistant. "
                "Keep answers concise, clear, and natural."
            )
        )


server = AgentServer()


@server.rtc_session(agent_name="grok-agent")
async def my_agent(ctx: agents.JobContext):
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Same pipeline as x.py, but with Deepgram Nova-3 STT.
    session = AgentSession(
        stt=deepgram.STT(
            model="nova-3",
            language="en-US",
            interim_results=True,
            punctuate=True,
        ),
        llm=inference.LLM(
            model="xai/grok-4-1-fast-non-reasoning",
        ),
        tts=inference.TTS(
            model="xai/tts-1",
            voice="ara",
            language="en",
        ),
        vad=silero.VAD.load(),
    )

    usage_collector = UsageCollector()
    wer_total = 0.0
    wer_count = 0
    stt_total_ms = 0.0
    stt_count = 0
    llm_total_ms = 0.0
    llm_count = 0
    tts_total_ms = 0.0
    tts_count = 0
    eou_total_ms = 0.0
    eou_count = 0

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        nonlocal stt_total_ms, stt_count, llm_total_ms, llm_count, tts_total_ms, tts_count, eou_total_ms, eou_count
        log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

        if isinstance(ev.metrics, STTMetrics):
            stt_total_ms += ev.metrics.duration * 1000
            stt_count += 1
            logger.info(
                "STT latency: %.0f ms | audio: %.0f ms | acquire: %.0f ms",
                ev.metrics.duration * 1000,
                ev.metrics.audio_duration * 1000,
                ev.metrics.acquire_time * 1000,
            )
        elif isinstance(ev.metrics, LLMMetrics):
            llm_total_ms += ev.metrics.duration * 1000
            llm_count += 1
            logger.info(
                "LLM latency: %.0f ms | TTFT: %.0f ms | tokens: %d",
                ev.metrics.duration * 1000,
                ev.metrics.ttft * 1000,
                ev.metrics.total_tokens,
            )
        elif isinstance(ev.metrics, TTSMetrics):
            tts_total_ms += ev.metrics.duration * 1000
            tts_count += 1
            logger.info(
                "TTS latency: %.0f ms | TTFB: %.0f ms | audio: %.0f ms",
                ev.metrics.duration * 1000,
                ev.metrics.ttfb * 1000,
                ev.metrics.audio_duration * 1000,
            )
        elif isinstance(ev.metrics, EOUMetrics):
            eou_total_ms += ev.metrics.transcription_delay * 1000
            eou_count += 1
            logger.info(
                "Turn latency: EOU %.0f ms | transcription %.0f ms | callback %.0f ms",
                ev.metrics.end_of_utterance_delay * 1000,
                ev.metrics.transcription_delay * 1000,
                ev.metrics.on_user_turn_completed_delay * 1000,
            )

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(ev: UserInputTranscribedEvent):
        nonlocal wer_total, wer_count
        logger.info("Transcript: %r (final=%s)", ev.transcript, ev.is_final)
        if ev.is_final and WER_REFERENCE:
            wer = _word_error_rate(WER_REFERENCE, ev.transcript)
            wer_total += wer
            wer_count += 1
            logger.info(
                "WER: %.2f%% | avg WER: %.2f%% | ref=%r | hyp=%r",
                wer * 100,
                (wer_total / wer_count) * 100,
                WER_REFERENCE,
                ev.transcript,
            )

    async def log_usage():
        logger.info("Usage summary: %s", usage_collector.get_summary())
        if wer_count:
            logger.info("Final average WER: %.2f%% over %d turns", (wer_total / wer_count) * 100, wer_count)
        if stt_count:
            logger.info("Avg STT latency: %.0f ms", stt_total_ms / stt_count)
        if llm_count:
            logger.info("Avg LLM latency: %.0f ms", llm_total_ms / llm_count)
        if tts_count:
            logger.info("Avg TTS latency: %.0f ms", tts_total_ms / tts_count)
        if eou_count:
            logger.info("Avg transcription delay: %.0f ms", eou_total_ms / eou_count)

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=NC(),
            ),
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your help."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
