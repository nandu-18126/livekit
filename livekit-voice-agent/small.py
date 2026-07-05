import logging
import os

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    ConversationItemAddedEvent,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    RoomOutputOptions,
    SessionUsageUpdatedEvent,
    WorkerOptions,
    cli,
    metrics,
    tts,
    tokenize,
)
from livekit.plugins import openai, silero, smallestai

logger = logging.getLogger("livekit-voice-agent")
load_dotenv()

VOICE_ID = os.getenv("VOICE_ID", "sophia")
LANGUAGE = os.getenv("LANGUAGE", "en")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")


class VoiceAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
    "You are a fast real-time voice assistant. "
    "Reply in one short natural sentence only. "
    "Avoid long explanations, lists, markdown, special characters, or multiple sentences."
),
        )

    async def on_enter(self):
        self.session.generate_reply()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


class LiveKitLatencyLogger:
    def __init__(self) -> None:
        self._eou_by_speech_id: dict[str, metrics.EOUMetrics] = {}
        self._llm_by_speech_id: dict[str, metrics.LLMMetrics] = {}
        self._tts_by_speech_id: dict[str, metrics.TTSMetrics] = {}
        self._printed_e2e_speech_ids: set[str] = set()

    def log(self, metric: metrics.AgentMetrics) -> None:
        if isinstance(metric, metrics.STTMetrics):
            print(
                "STT metrics: "
                f"duration={metric.duration * 1000:.0f} ms, "
                f"audio={metric.audio_duration:.2f}s, "
                f"streamed={metric.streamed}",
                flush=True,
            )
            logger.info(
                "STT metrics: duration=%.3fs audio_duration=%.3fs streamed=%s",
                metric.duration,
                metric.audio_duration,
                metric.streamed,
            )
            return

        if isinstance(metric, metrics.EOUMetrics):
            logger.info(
                "EOU metrics: end_of_utterance_delay=%.3fs transcription_delay=%.3fs "
                "on_user_turn_completed_delay=%.3fs speech_id=%s",
                metric.end_of_utterance_delay,
                metric.transcription_delay,
                metric.on_user_turn_completed_delay,
                metric.speech_id,
            )
            if metric.speech_id:
                self._eou_by_speech_id[metric.speech_id] = metric
                print(
                    "STT TTFB from LiveKit EOU metrics: "
                    f"{metric.transcription_delay * 1000:.0f} ms "
                    f"(EOU={metric.end_of_utterance_delay * 1000:.0f} ms, "
                    f"callback={metric.on_user_turn_completed_delay * 1000:.0f} ms, "
                    f"speech_id={metric.speech_id})",
                    flush=True,
                )
                self._log_e2e_latency(metric.speech_id)
            return

        if isinstance(metric, metrics.LLMMetrics):
            logger.info(
                "LLM metrics: model=%s duration=%.3fs ttft=%.3fs tokens=%s tokens_per_second=%.2f speech_id=%s",
                LLM_MODEL,
                metric.duration,
                metric.ttft,
                metric.total_tokens,
                metric.tokens_per_second,
                metric.speech_id,
            )
            if metric.speech_id:
                self._llm_by_speech_id[metric.speech_id] = metric
                self._log_e2e_latency(metric.speech_id)
            return

        if isinstance(metric, metrics.TTSMetrics):
            print(
                "TTS TTFB from LiveKit metrics: "
                f"{metric.ttfb * 1000:.0f} ms "
                f"(TTS total={metric.duration * 1000:.0f} ms, "
                f"audio={metric.audio_duration:.2f}s, "
                f"speech_id={metric.speech_id or 'n/a'})",
                flush=True,
            )
            logger.info(
                "TTS metrics: duration=%.3fs ttfb=%.3fs audio_duration=%.3fs characters=%s speech_id=%s",
                metric.duration,
                metric.ttfb,
                metric.audio_duration,
                metric.characters_count,
                metric.speech_id,
            )
            if metric.speech_id:
                self._tts_by_speech_id[metric.speech_id] = metric
                self._log_e2e_latency(metric.speech_id)

    def log_conversation_item(self, event: ConversationItemAddedEvent) -> None:
        item = event.item
        if getattr(item, "type", None) != "message":
            return
        if item.role != "user":
            return

        metrics_report = item.metrics
        transcription_delay = metrics_report.get("transcription_delay")
        end_of_turn_delay = metrics_report.get("end_of_turn_delay")
        on_user_turn_completed_delay = metrics_report.get("on_user_turn_completed_delay")
        if transcription_delay is None and end_of_turn_delay is None:
            return

        logger.info(
            "STT latency (LiveKit user message): transcription_delay=%.3fs "
            "end_of_turn_delay=%s on_user_turn_completed_delay=%s",
            transcription_delay if transcription_delay is not None else -1.0,
            f"{end_of_turn_delay:.3f}s" if end_of_turn_delay is not None else "n/a",
            (
                f"{on_user_turn_completed_delay:.3f}s"
                if on_user_turn_completed_delay is not None
                else "n/a"
            ),
        )

    def log_usage(self, event: SessionUsageUpdatedEvent) -> None:
        logger.info("Session usage updated: %s", event.usage)

    def _log_e2e_latency(self, speech_id: str) -> None:
        if speech_id in self._printed_e2e_speech_ids:
            return

        eou_metric = self._eou_by_speech_id.get(speech_id)
        llm_metric = self._llm_by_speech_id.get(speech_id)
        tts_metric = self._tts_by_speech_id.get(speech_id)
        if eou_metric is None or llm_metric is None or tts_metric is None:
            return

        self._printed_e2e_speech_ids.add(speech_id)
        response_ttfb = (
            eou_metric.end_of_utterance_delay
            + eou_metric.transcription_delay
            + eou_metric.on_user_turn_completed_delay
            + llm_metric.ttft
            + tts_metric.ttfb
        )
        overall_e2e_latency = (
            eou_metric.end_of_utterance_delay
            + eou_metric.transcription_delay
            + eou_metric.on_user_turn_completed_delay
            + llm_metric.duration
            + tts_metric.duration
        )
        print(
            "End-to-end latency from LiveKit metrics: "
            f"response_ttfb={response_ttfb * 1000:.0f} ms, "
            f"overall={overall_e2e_latency * 1000:.0f} ms "
            f"(STT TTFB={eou_metric.transcription_delay * 1000:.0f} ms, "
            f"LLM TTFT={llm_metric.ttft * 1000:.0f} ms, "
            f"TTS TTFB={tts_metric.ttfb * 1000:.0f} ms, "
            f"speech_id={speech_id})",
            flush=True,
        )
        logger.info(
            "E2E latency metrics: response_ttfb=%.3fs overall_e2e_latency=%.3fs speech_id=%s",
            response_ttfb,
            overall_e2e_latency,
            speech_id,
        )


async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=smallestai.STT(language=LANGUAGE),
        llm=openai.LLM(
            model=LLM_MODEL,
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=GROQ_BASE_URL,
        ),
        
            tts=smallestai.TTS(
                model="lightning-v3.1",
                voice_id=VOICE_ID,
                language=LANGUAGE,
            )
            
        
    )

    latency_logger = LiveKitLatencyLogger()

    @session.on("conversation_item_added")
    def _on_conversation_item_added(ev: ConversationItemAddedEvent):
        latency_logger.log_conversation_item(ev)

    @session.on("session_usage_updated")
    def _on_session_usage_updated(ev: SessionUsageUpdatedEvent):
        latency_logger.log_usage(ev)

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        latency_logger.log(ev.metrics)

    async def log_usage():
        summary = session.usage
        logger.info("Final session usage: %s", summary)

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=VoiceAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(),
        room_output_options=RoomOutputOptions(transcription_enabled=True),
    )


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
