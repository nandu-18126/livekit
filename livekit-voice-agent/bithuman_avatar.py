import logging
import os
import time
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RunContext,
    cli,
    inference,
    metrics,
    room_io,
)
from livekit.agents.llm import function_tool
from livekit.plugins.openai import LLM as OpenAILLM
from livekit.plugins import deepgram, silero
from livekit.plugins.turn_detector.english import EnglishModel

try:
    from livekit.plugins import bithuman
except ImportError as exc:
    raise RuntimeError(
        "The bitHuman plugin is not installed. Run: pip install livekit-plugins-bithuman"
    ) from exc


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("lyra-bithuman-agent")

load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
BITHUMAN_API_SECRET = os.getenv("BITHUMAN_API_SECRET", "").strip()
BITHUMAN_AGENT_ID = os.getenv("BITHUMAN_AGENT_ID", "").strip()
BITHUMAN_MODEL = os.getenv("BITHUMAN_MODEL", "essence").strip() or "essence"

if not DEEPGRAM_API_KEY:
    raise RuntimeError("Set DEEPGRAM_API_KEY in .env to use Deepgram STT.")
if not GROQ_API_KEY:
    raise RuntimeError("Set GROQ_API_KEY in .env to use Groq Llama.")
if not BITHUMAN_API_SECRET:
    raise RuntimeError("Set BITHUMAN_API_SECRET in .env to use bitHuman.")
if not BITHUMAN_AGENT_ID:
    raise RuntimeError("Set BITHUMAN_AGENT_ID in .env to choose your bitHuman avatar.")


class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a simple AI assistant. "
                "Answer the user's questions clearly and directly. "
                "Keep replies short, natural, and helpful. "
                "Speak only in English."
            ),
        )

    @function_tool
    async def lookup_weather(self, context: RunContext, location: str):
        return f"The weather in {location} is sunny."


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="lyra-bithuman-agent")
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    start_ts = time.perf_counter()
    logger.info("Starting bitHuman avatar session for room=%s", ctx.room.name)

    session = AgentSession(
        stt=deepgram.STT(
            model="nova-3",
            language="en-US",
            interim_results=True,
            punctuate=True,
            api_key=DEEPGRAM_API_KEY,
        ),
        llm=OpenAILLM(
            model="llama-3.1-8b-instant",
            api_key=GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1",
        ),
        tts=inference.TTS(
            "cartesia/sonic-3",
            voice="e8e5fffb-252c-436d-b842-8879b84445b6",
        ),
        turn_detection=EnglishModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    avatar = bithuman.AvatarSession(
        avatar_id=BITHUMAN_AGENT_ID,
        api_secret=BITHUMAN_API_SECRET,
        model=BITHUMAN_MODEL,
    )

    logger.info("Starting bitHuman avatar with model=%s...", BITHUMAN_MODEL)
    await avatar.start(session, room=ctx.room)
    logger.info("bitHuman avatar started in %.0f ms", (time.perf_counter() - start_ts) * 1000)

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        logger.info("Usage: %s", usage_collector.get_summary())

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
        room_output_options=room_io.RoomOutputOptions(
            audio_enabled=False,
        ),
    )
    logger.info("AgentSession started in %.0f ms", (time.perf_counter() - start_ts) * 1000)

    await session.generate_reply(
        instructions="Say hello briefly and ask how you can help."
    )


if __name__ == "__main__":
    cli.run_app(server)
