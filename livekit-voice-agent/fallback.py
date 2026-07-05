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
    tts,
)

from livekit.agents.llm import function_tool
from livekit.plugins.openai import LLM as OpenAILLM

from livekit.plugins import (
    silero,
    deepgram,
    inworld,
)

logger = logging.getLogger("basic-agent")

load_dotenv()


class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "Your name is Kelly. "
                "You interact with users via voice. "
                "Keep responses friendly and engaging. "
                "Do not use emojis or special characters. "
                "Speak only in English."
            ),
        )

    async def on_enter(self):
        self.session.generate_reply(
            allow_interruptions=False
        )

    @function_tool
    async def lookup_weather(
        self,
        context: RunContext,
        location: str,
        latitude: str,
        longitude: str,
    ):
        logger.info(f"Looking up weather for {location}")
        return "Sunny with a temperature of 70 degrees."


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="voice-assistant")
async def entrypoint(ctx: JobContext):

    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    session = AgentSession(

        # STT
        stt=deepgram.STT(
            model="nova-3",
            language="multi",
            api_key=os.getenv("DEEPGRAM_API_KEY"),
        ),

        # LLM
        llm=OpenAILLM(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        ),

        # TTS FALLBACK
        tts=tts.FallbackAdapter(
            [

                # PRIMARY TTS (INTENTIONALLY FAILING)
                inference.TTS(
                    "cartesia/sonic-3",
                    voice="wrong_voice_id",
                ),

                # FALLBACK TTS (INWORLD)
                inworld.TTS(
                    model="inworld-tts-1.5-max",
                    voice="Ashley",
                    api_key=os.getenv("INWORLD_API_KEY"),
                ),

            ]
        ),

        vad=ctx.proc.userdata["vad"],

        preemptive_generation=True,
        resume_false_interruption=True,
        false_interruption_timeout=1.0,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)