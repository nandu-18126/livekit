import logging
import os
import time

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
)
from livekit.plugins import openai, silero, smallestai

logger = logging.getLogger("livekit-voice-agent")
logging.basicConfig(level=logging.INFO)
load_dotenv()

VOICE_ID = os.getenv("VOICE_ID", "sophia")
LANGUAGE = os.getenv("LANGUAGE", "en")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL = os.getenv(
    "GROQ_BASE_URL",
    "https://api.groq.com/openai/v1",
)


class VoiceAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a fast realtime voice assistant. "
                "Reply in one short natural sentence only."
            ),
        )

    async def on_enter(self):
        pass



def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


class LiveKitLatencyLogger:
    def __init__(self):
        self.latest_eou = None
        self.latest_llm = None
        self.latest_tts = None

        self.first_interim_at = None
        self.final_transcript_at = None
        self.user_speech_start_at = None

    def mark_user_speech_start(self):
        if self.user_speech_start_at is None:
            self.user_speech_start_at = time.perf_counter()

    def mark_interim(self):
        if self.first_interim_at is None:
            self.first_interim_at = time.perf_counter()

    def mark_final(self):
        self.final_transcript_at = time.perf_counter()

    def reset_turn(self):
        self.first_interim_at = None
        self.final_transcript_at = None
        self.user_speech_start_at = None
        self.latest_eou = None
        self.latest_llm = None
        self.latest_tts = None

    def log(self, metric: metrics.AgentMetrics):

        # ---------------- STT ----------------
        if isinstance(metric, metrics.STTMetrics):

            print(
                "\n========== STT Metrics ==========",
                flush=True,
            )

            print(
                f"STT duration: "
                f"{metric.duration * 1000:.0f} ms",
                flush=True,
            )

            print(
                f"STT audio duration: "
                f"{metric.audio_duration:.2f} s",
                flush=True,
            )

            print(
                f"STT streamed: "
                f"{metric.streamed}",
                flush=True,
            )

            return

        # ---------------- EOU ----------------
        if isinstance(metric, metrics.EOUMetrics):

            self.latest_eou = metric

            print(
                "\n========== EOU Metrics ==========",
                flush=True,
            )

            print(
                f"End of utterance delay: "
                f"{metric.end_of_utterance_delay * 1000:.0f} ms",
                flush=True,
            )

            print(
                f"Transcription delay: "
                f"{metric.transcription_delay * 1000:.0f} ms",
                flush=True,
            )

            print(
                f"User turn callback delay: "
                f"{metric.on_user_turn_completed_delay * 1000:.0f} ms",
                flush=True,
            )

            return

        # ---------------- LLM ----------------
        if isinstance(metric, metrics.LLMMetrics):

            self.latest_llm = metric

            print(
                "\n========== LLM Metrics ==========",
                flush=True,
            )

            print(
                f"LLM TTFT: "
                f"{metric.ttft * 1000:.0f} ms",
                flush=True,
            )

            print(
                f"LLM duration: "
                f"{metric.duration * 1000:.0f} ms",
                flush=True,
            )

            print(
                f"LLM tokens: "
                f"{metric.total_tokens}",
                flush=True,
            )

            return

        # ---------------- TTS ----------------
        if isinstance(metric, metrics.TTSMetrics):

            if metric.ttfb < 0:

                print(
                    "\n========== TTS Metrics ==========",
                    flush=True,
                )

                print(
                    "TTS interrupted before first audio frame",
                    flush=True,
                )

                return

            self.latest_tts = metric

            print(
                "\n========== TTS Metrics ==========",
                flush=True,
            )

            print(
                f"TTS TTFB: "
                f"{metric.ttfb * 1000:.0f} ms",
                flush=True,
            )

            print(
                f"TTS total duration: "
                f"{metric.duration * 1000:.0f} ms",
                flush=True,
            )

            print(
                f"TTS audio duration: "
                f"{metric.audio_duration:.2f} s",
                flush=True,
            )

            print(
                f"TTS characters: "
                f"{metric.characters_count}",
                flush=True,
            )

            self._print_e2e()

    def _print_e2e(self):

        if (
            self.latest_eou is None
            or self.latest_llm is None
            or self.latest_tts is None
        ):
            return

        eou = self.latest_eou
        llm = self.latest_llm
        tts = self.latest_tts

        response_ttfb = (
            eou.end_of_utterance_delay
            + eou.transcription_delay
            + eou.on_user_turn_completed_delay
            + llm.ttft
            + tts.ttfb
        )

        overall_e2e = (
            eou.end_of_utterance_delay
            + eou.transcription_delay
            + eou.on_user_turn_completed_delay
            + llm.duration
            + tts.duration
        )

        print(
            "\n========== RESPONSE TTFB ==========",
            flush=True,
        )

        print(
            f"Total Response TTFB: "
            f"{response_ttfb * 1000:.0f} ms",
            flush=True,
        )

        print(
            f"Overall E2E Latency: "
            f"{overall_e2e * 1000:.0f} ms",
            flush=True,
        )

        # ---------------- STT TTFT ----------------
        if (
            self.user_speech_start_at
            and self.first_interim_at
        ):

            interim_ms = (
                self.first_interim_at
                - self.user_speech_start_at
            ) * 1000

            print(
                f"First interim transcript latency: "
                f"{interim_ms:.0f} ms",
                flush=True,
            )

        # ---------------- FINAL STT ----------------
        if (
            self.user_speech_start_at
            and self.final_transcript_at
        ):

            final_ms = (
                self.final_transcript_at
                - self.user_speech_start_at
            ) * 1000

            print(
                f"Final transcript latency: "
                f"{final_ms:.0f} ms",
                flush=True,
            )


async def entrypoint(ctx: JobContext):

    ctx.log_context_fields = {
        "room": ctx.room.name
    }

    usage_collector = metrics.UsageCollector()

    session = AgentSession(

        vad=ctx.proc.userdata["vad"],

        stt=smallestai.STT(
            language=LANGUAGE,
            eou_timeout_ms=0,
            diarize=False,
            word_timestamps=False,
        ),

        llm=openai.LLM(
            model=LLM_MODEL,
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=GROQ_BASE_URL,
        ),

        tts=smallestai.TTS(
            model="lightning-v3.1",
            voice_id=VOICE_ID,
            language=LANGUAGE,
        ),
    )

    latency_logger = LiveKitLatencyLogger()

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(ev):

        if latency_logger.user_speech_start_at is None:
            latency_logger.mark_user_speech_start()

        if ev.transcript and not ev.is_final:

            latency_logger.mark_interim()

            print(
                "\n========== INTERIM TRANSCRIPT ==========",
                flush=True,
            )

            print(
                f"Interim transcript: "
                f"{ev.transcript}",
                flush=True,
            )

        if ev.is_final:

            latency_logger.mark_final()

            print(
                "\n========== FINAL TRANSCRIPT ==========",
                flush=True,
            )

            print(
                f"Final transcript: "
                f"{ev.transcript}",
                flush=True,
            )

    @session.on("conversation_item_added")
    def _on_conversation_item_added(
        ev: ConversationItemAddedEvent,
    ):

        item = ev.item

        if getattr(item, "type", None) == "message":

            logger.info(
                "Conversation item added"
            )

    @session.on("session_usage_updated")
    def _on_session_usage_updated(
        ev: SessionUsageUpdatedEvent,
    ):

        logger.info(
            "Session usage updated: %s",
            ev.usage,
        )

    @session.on("metrics_collected")
    def _on_metrics_collected(
        ev: MetricsCollectedEvent,
    ):

        metrics.log_metrics(ev.metrics)

        usage_collector.collect(ev.metrics)

        for metric in ev.metrics:
            latency_logger.log(metric)

    async def log_usage():

        summary = usage_collector.get_summary()

        logger.info(
            "Final session usage: %s",
            summary,
        )

    ctx.add_shutdown_callback(log_usage)

    await session.start(

        agent=VoiceAgent(),

        room=ctx.room,

        room_input_options=RoomInputOptions(
            close_on_disconnect=False,
            text_enabled=False,
        ),

        room_output_options=RoomOutputOptions(
            transcription_enabled=True,
        ),
    )


if __name__ == "__main__":

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        )
    )