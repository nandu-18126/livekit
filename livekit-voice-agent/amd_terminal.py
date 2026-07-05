import logging
import os

from dotenv import load_dotenv

from livekit.agents import (
    AMD,
    NOT_GIVEN,
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
)
from livekit.plugins import cartesia, deepgram, silero
from livekit.plugins.openai import LLM as OpenAILLM
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("amd-terminal")

load_dotenv()


class AMDTestAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are an AI voice assistant calling customer Varsha regarding an enquiry. "
                "Introduce yourself politely and speak in a natural, professional, and friendly manner. "
                "Keep responses brief and conversational. "
                "Assist the customer clearly and professionally throughout the conversation. "
                "Speak only in English."
            )
        )


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="amd-terminal")
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    session = AgentSession(
        stt=deepgram.STT(
            model="nova-3",
            language="multi",
            api_key=os.getenv("DEEPGRAM_API_KEY"),
        ),
        llm=OpenAILLM(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        ),
        tts=cartesia.TTS(
            model=os.getenv("CARTESIA_MODEL", "sonic-3"),
            voice=os.getenv(
                "CARTESIA_VOICE",
                "e8e5fffb-252c-436d-b842-8879b84445b6",
            ),
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
        resume_false_interruption=True,
        false_interruption_timeout=1.0,
    )

    await session.start(
        agent=AMDTestAgent(),
        room=ctx.room,
    )

    logger.info(
        "AMD terminal test started. Speak or play voicemail/IVR audio now."
    )

    async with AMD(
        session,
        participant_identity=NOT_GIVEN,
    ) as detector:
        result = await detector.execute()

    logger.info(
        "AMD result",
        extra={
            "category": str(result.category),
            "transcript": result.transcript,
        },
    )

    print()
    print("========== AMD RESULT ==========")
    print(f"Category: {result.category}")
    print(f"Transcript: {result.transcript}")
    print("===============================")
    print()

    if result.category in ["human", "uncertain"]:
        logger.info(
            "Human detected, starting conversation",
            extra={"transcript": result.transcript},
        )

        speech_handle = session.generate_reply(
            instructions="Introduce yourself politely and begin the conversation.",
        )
        await speech_handle.wait_for_playout()

    elif result.category == "machine-ivr":
        logger.info(
            "IVR detected",
            extra={"transcript": result.transcript},
        )

        speech_handle = session.generate_reply(
            instructions="You reached an IVR system.",
        )
        await speech_handle.wait_for_playout()

    elif result.category == "machine-vm":
        logger.info(
            "Voicemail detected",
            extra={"transcript": result.transcript},
        )

        speech_handle = session.generate_reply(
            instructions=(
                "Leave a short professional voicemail asking "
                "the customer to call back."
            ),
        )
        await speech_handle.wait_for_playout()

    elif result.category == "machine-unavailable":
        logger.info(
            "Mailbox unavailable",
            extra={"transcript": result.transcript},
        )

        speech_handle = session.generate_reply(
            instructions=(
                "Say a brief professional message for an unavailable customer."
            ),
        )
        await speech_handle.wait_for_playout()

    ctx.shutdown(f"AMD result: {result.category}")


if __name__ == "__main__":
    cli.run_app(server)
