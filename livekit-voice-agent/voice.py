import logging
import os

from dotenv import load_dotenv

from livekit import api, rtc
from livekit.agents import (
    AMD,
    NOT_GIVEN,
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    cli,
)

from livekit.plugins import (
    silero,
    deepgram,
    cartesia,
)

from livekit.plugins.openai import LLM as OpenAILLM
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("amd-agent")

load_dotenv()


def env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------
# AGENT
# ---------------------------------------------------

class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
    "You are an AI voice assistant calling customer Varsha regarding an enquiry. "
    "Introduce yourself politely and speak in a natural, professional, and friendly manner. "
    "Keep responses brief and conversational. "
    "Assist the customer clearly and professionally throughout the conversation. "
    "Speak only in English."
),
        )


# ---------------------------------------------------
# SERVER
# ---------------------------------------------------

server = AgentServer()


# ---------------------------------------------------
# PREWARM VAD
# ---------------------------------------------------

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


# ---------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------

@server.rtc_session(agent_name="varsha")
async def entrypoint(ctx: JobContext):

    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    logger.info(f"Room Name: {ctx.room.name}")

    # ---------------------------------------------------
    # SESSION
    # ---------------------------------------------------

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

        # TTS
        tts=cartesia.TTS(
            model=os.getenv("CARTESIA_MODEL", "sonic-3"),
            voice=os.getenv("CARTESIA_VOICE", "e8e5fffb-252c-436d-b842-8879b84445b6"),
        ),

        turn_detection=MultilingualModel(),

        vad=ctx.proc.userdata["vad"],

        preemptive_generation=True,
        resume_false_interruption=True,
        false_interruption_timeout=1.0,
    )

    # ---------------------------------------------------
    # START SESSION
    # ---------------------------------------------------

    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            close_on_disconnect=False,
            text_enabled=False,
        ),
    )

    # ---------------------------------------------------
    # SIP CONFIG
    # ---------------------------------------------------

    phone_number = (
        os.getenv("SIP_PHONE_NUMBER")
        or os.getenv("CALL_TO_PHONE")
        or os.getenv("LIVEKIT_SIP_CALL_TO")
    )
    sip_number = (
    
        os.getenv("LIVEKIT_SIP_NUMBER")
        or os.getenv("SIP_NUMBER")
        or os.getenv("TWILIO_PHONE_NUMBER")
    )
    participant_identity = os.getenv("SIP_PARTICIPANT_IDENTITY", "phone-user")
    outbound_trunk_id = (
        os.getenv("SIP_OUTBOUND_TRUNK_ID")
        or os.getenv("LIVEKIT_SIP_OUTBOUND_TRUNK")
        or os.getenv("SIP_TRUNK_ID")
    )
    skip_sip_call = env_flag("AMD_TEST_WITHOUT_CALL")

    # ---------------------------------------------------
    # FOCUS ROOM AUDIO
    # ---------------------------------------------------

    try:
        active_room_io = session.room_io
    except RuntimeError as exc:
        raise RuntimeError(
            "Phone calls cannot be triggered with `voice.py console` because "
            "console mode does not start the session with a real LiveKit room. "
            "Run `python voice.py connect --room voice-call` instead."
        ) from exc

    if not active_room_io:
        raise RuntimeError(
            "session room_io is unavailable. "
            "Make sure you use dev or start commands"
        )

    if participant_identity:
        active_room_io.set_participant(participant_identity)

    # ---------------------------------------------------
    # CREATE OR WAIT FOR PARTICIPANT BEFORE AMD
    # ---------------------------------------------------

    if skip_sip_call:
        logger.info(
            "Skipping SIP call for AMD test mode. Waiting for participant.",
            extra={"participant_identity": participant_identity},
        )

        participant = await ctx.wait_for_participant(
            identity=participant_identity
        )

        logger.info(
            "Test participant joined",
            extra={
                "actual_identity": participant.identity,
                "expected_identity": participant_identity,
                "kind": participant.kind,
            },
        )

    elif phone_number and outbound_trunk_id and participant_identity:

        logger.info(
            f"Creating SIP participant for {participant_identity}"
        )

        await ctx.api.sip.create_sip_participant(
            api.CreateSIPParticipantRequest(
                room_name=ctx.room.name,
                sip_trunk_id=outbound_trunk_id,
                sip_number=sip_number,
                sip_call_to=phone_number,
                participant_identity=participant_identity,
                wait_until_answered=True,
            )
        )

        # ---------------------------------------------------
        # WAIT FOR CALL ANSWER
        # ---------------------------------------------------

        participant = await ctx.wait_for_participant(
            identity=participant_identity
        )

        logger.info(
            "Participant joined",
            extra={
                "actual_identity": participant.identity,
                "expected_identity": participant_identity,
                "kind": participant.kind,
                "audio_tracks_subscribed": [
                    pub.sid
                    for pub in participant.track_publications.values()
                    if pub.subscribed
                    and pub.kind == rtc.TrackKind.KIND_AUDIO
                ],
            },
        )
    else:
        missing = [
            name
            for name, value in {
                "CALL_TO_PHONE or SIP_PHONE_NUMBER": phone_number,
                "LIVEKIT_SIP_NUMBER or TWILIO_PHONE_NUMBER": sip_number,
                "LIVEKIT_SIP_OUTBOUND_TRUNK or SIP_OUTBOUND_TRUNK_ID": outbound_trunk_id,
                "SIP_PARTICIPANT_IDENTITY": participant_identity,
            }.items()
            if not value
        ]
        raise RuntimeError(
            "Cannot place outbound SIP call. Missing env var(s): "
            + ", ".join(missing)
        )

    # ---------------------------------------------------
    # AMD STARTS AFTER PARTICIPANT IS AVAILABLE
    # ---------------------------------------------------

    async with AMD(
        session,
        participant_identity=participant_identity or NOT_GIVEN,
        detection_options={
            "timeout": 30.0,
            "no_speech_threshold": 15.0,
            "machine_silence_threshold": 2.5,
        },
    ) as detector:

        # ---------------------------------------------------
        # RUN AMD
        # ---------------------------------------------------

        logger.info("Running AMD detection...")

        result = await detector.execute()

        logger.info(f"AMD result: {result.category}")

        # ---------------------------------------------------
        # HUMAN
        # ---------------------------------------------------

        if result.category in ["human", "uncertain"] and not result.transcript.strip():

            logger.info(
                "AMD returned human/uncertain with an empty transcript; not treating as human",
                extra={"transcript": result.transcript},
            )

            if env_flag("AMD_HANGUP_ON_UNAVAILABLE"):
                ctx.shutdown("No AMD transcript")

        elif result.category in ["human", "uncertain"]:

            logger.info(
                "Human detected, starting conversation",
                extra={"transcript": result.transcript},
            )

            await session.generate_reply(
                instructions=(
                    "Introduce yourself politely and begin the conversation."
                ),
            )

        # ---------------------------------------------------
        # IVR
        # ---------------------------------------------------

        elif result.category == "machine-ivr":

            logger.info(
                "IVR detected",
                extra={"transcript": result.transcript},
            )

            await session.generate_reply(
                instructions=(
                    "You reached an IVR system."
                ),
            )

        # ---------------------------------------------------
        # VOICEMAIL
        # ---------------------------------------------------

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

            logger.info("Voicemail completed")

            ctx.shutdown("Voicemail detected")

        # ---------------------------------------------------
        # UNAVAILABLE
        # ---------------------------------------------------

        elif result.category == "machine-unavailable":

            logger.info(
                "Mailbox unavailable",
                extra={"transcript": result.transcript},
            )

            if env_flag("AMD_HANGUP_ON_UNAVAILABLE"):
                ctx.shutdown("Mailbox unavailable")
            else:
                logger.info(
                    "Continuing call despite machine-unavailable AMD result. "
                    "Set AMD_HANGUP_ON_UNAVAILABLE=true to hang up automatically.",
                )

                await session.generate_reply(
                    instructions=(
                        "Introduce yourself politely and begin the conversation."
                    ),
                )

    # ---------------------------------------------------
    # CLEANUP
    # ---------------------------------------------------

    async def hangup():
        await ctx.api.room.delete_room(
            api.DeleteRoomRequest(
                room=ctx.room.name,
            )
        )

    ctx.add_shutdown_callback(hangup)


# ---------------------------------------------------
# RUN APP
# ---------------------------------------------------

if __name__ == "__main__":
    cli.run_app(server)
