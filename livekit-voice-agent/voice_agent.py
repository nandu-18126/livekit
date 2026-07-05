import logging
import os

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
from livekit.plugins import silero
from livekit.plugins.openai import LLM as OpenAILLM
from livekit.plugins.turn_detector.english import EnglishModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("lyra-voice-only-agent")

load_dotenv()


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


@server.rtc_session(agent_name="lyra-voice-only-agent")
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}
    logger.info("Starting voice-only session for room=%s", ctx.room.name)

    session = AgentSession(
        stt=inference.STT("deepgram/nova-3", language="multi"),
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
    )

    await session.generate_reply(
        instructions="Say hello briefly and ask how you can help."
    )


if __name__ == "__main__":
    cli.run_app(server)
