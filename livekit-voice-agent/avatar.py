import logging
import os
import time
from dotenv import load_dotenv

from livekit import agents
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
    from livekit.plugins import keyframe
except ImportError as exc:
    raise RuntimeError(
        "The Keyframe plugin is not installed. Install livekit-agents[keyframe] to run avatar.py."
    ) from exc

# -----------------------
# Setup
# -----------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("lyra-agent")

load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "").strip()
if not DEEPGRAM_API_KEY:
    raise RuntimeError("Set DEEPGRAM_API_KEY in .env to use Deepgram STT.")

# -----------------------
# Agent (LLM behavior)
# -----------------------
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
    async def lookup_weather(
        self, context: RunContext, location: str
    ):
        return f"The weather in {location} is sunny."

# -----------------------
# Server setup
# -----------------------
server = AgentServer()

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

server.setup_fnc = prewarm

# -----------------------
# Main entrypoint
# -----------------------
@server.rtc_session(agent_name="lyra-voice-agent")
async def entrypoint(ctx: JobContext):

    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    start_ts = time.perf_counter()
    logger.info("Starting avatar session for room=%s", ctx.room.name)

    # 🎙️ Voice pipeline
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
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        ),
        tts=inference.TTS(
            "cartesia/sonic-3",
            voice="e8e5fffb-252c-436d-b842-8879b84445b6"
        ),
        turn_detection=EnglishModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    # 🎭 Lyra Avatar
    persona_id = os.getenv("KEYFRAME_PERSONA_ID", "").strip()
    persona_slug = os.getenv("KEYFRAME_PERSONA_SLUG", "public:cosmo_persona-1.5-live").strip()
    avatar_kwargs = {"persona_id": persona_id} if persona_id else {"persona_slug": persona_slug}
    avatar = keyframe.AvatarSession(**avatar_kwargs)

    logger.info("Starting Keyframe avatar...")
    await avatar.start(session, room=ctx.room)
    logger.info("Keyframe avatar started in %.0f ms", (time.perf_counter() - start_ts) * 1000)

    # Metrics tracking
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        logger.info(f"Usage: {usage_collector.get_summary()}")

    ctx.add_shutdown_callback(log_usage)

    # ▶️ Start session
    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )
    logger.info("AgentSession started in %.0f ms", (time.perf_counter() - start_ts) * 1000)

    # Kick off the first line explicitly so the avatar starts speaking right away.
    await session.generate_reply(
        instructions="Say hello briefly and ask how you can help."
    )

# -----------------------
# Run app
# -----------------------
if __name__ == "__main__":
    cli.run_app(server)