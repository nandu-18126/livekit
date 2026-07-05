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
from livekit.plugins import deepgram, silero, liveavatar
from livekit.plugins.turn_detector.english import EnglishModel

# -----------------------
# Setup
# -----------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("heygen-agent")

load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "").strip()

if not DEEPGRAM_API_KEY:
    raise RuntimeError("Set DEEPGRAM_API_KEY in .env")

# -----------------------
# Agent
# -----------------------
class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a helpful AI assistant. "
                "Speak naturally and clearly. "
                "Keep responses short."
            ),
        )

    @function_tool
    async def lookup_weather(
        self,
        context: RunContext,
        location: str,
    ):
        return f"The weather in {location} is sunny."

# -----------------------
# Server
# -----------------------
server = AgentServer()

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

server.setup_fnc = prewarm

# -----------------------
# Main
# -----------------------
@server.rtc_session(agent_name="heygen-avatar-agent")
async def entrypoint(ctx: JobContext):

    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    start_ts = time.perf_counter()

    logger.info("Starting session...")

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
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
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

    # 🎭 HeyGen LiveAvatar
    avatar = liveavatar.AvatarSession(
        avatar_id=os.getenv("LIVEAVATAR_AVATAR_ID"),
        api_key=os.getenv("LIVEAVATAR_API_KEY"),
        is_sandbox=True,
        avatar_participant_identity="heygen-avatar-video",
        avatar_participant_name="HeyGen Avatar",
        video_quality="low",
    )

    logger.info("Starting HeyGen avatar...")

    await avatar.start(session, room=ctx.room)

    logger.info(
        "Avatar started in %.0f ms",
        (time.perf_counter() - start_ts) * 1000,
    )

    # -----------------------
    # Metrics
    # -----------------------
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent):

        metrics.log_metrics(ev.metrics)

        usage_collector.collect(ev.metrics)

        logger.info(f"Metrics Event: {ev.metrics}")

    async def log_usage():
        logger.info(
            f"Usage Summary: {usage_collector.get_summary()}"
        )

    ctx.add_shutdown_callback(log_usage)

    # ▶️ Start Session
    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )

    logger.info(
        "AgentSession started in %.0f ms",
        (time.perf_counter() - start_ts) * 1000,
    )

    # Initial greeting
    await session.generate_reply(
        instructions="Say hello briefly and ask how you can help."
    )

# -----------------------
# Run
# -----------------------
if __name__ == "__main__":
    cli.run_app(server)
