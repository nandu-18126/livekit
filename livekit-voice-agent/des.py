import os
import asyncio
from dotenv import load_dotenv
from livekit import api
from livekit.protocol.room import CreateRoomRequest
from livekit.protocol.sip import CreateSIPParticipantRequest

load_dotenv()

SIP_TRUNK_ID = os.getenv("LIVEKIT_SIP_OUTBOUND_TRUNK") or os.getenv("SIP_TRUNK_ID", "")
SIP_NUMBER = os.getenv("LIVEKIT_SIP_NUMBER") or os.getenv("SIP_NUMBER") or os.getenv("TWILIO_PHONE_NUMBER", "")
SIP_CALL_TO = os.getenv("CALL_TO_PHONE") or os.getenv("SIP_CALL_TO") or os.getenv("LIVEKIT_SIP_CALL_TO", "")
ROOM_NAME = os.getenv("ROOM_NAME") or os.getenv("LIVEKIT_ROOM_NAME") or "voice-call"
PARTICIPANT_IDENTITY = os.getenv("PARTICIPANT_IDENTITY", "sip-test")
PARTICIPANT_NAME = os.getenv("PARTICIPANT_NAME", "Outbound Call")

async def main():
    lk = api.LiveKitAPI(
        os.environ["LIVEKIT_URL"],
        os.environ["LIVEKIT_API_KEY"],
        os.environ["LIVEKIT_API_SECRET"],
    )

    try:
        if not SIP_TRUNK_ID:
            raise RuntimeError(
                "Missing SIP trunk id. Set LIVEKIT_SIP_OUTBOUND_TRUNK in .env."
            )
        if not SIP_NUMBER:
            raise RuntimeError(
                "Missing SIP caller number. Set LIVEKIT_SIP_NUMBER in .env."
            )
        if not SIP_CALL_TO:
            raise RuntimeError(
                "Missing destination number. Set CALL_TO_PHONE in .env."
            )

        print(f"Creating room: {ROOM_NAME}")
        print(f"Calling: {SIP_CALL_TO}")
        print(f"Using trunk: {SIP_TRUNK_ID}")

        await lk.room.create_room(CreateRoomRequest(name=ROOM_NAME))

        req = CreateSIPParticipantRequest(
            sip_trunk_id=SIP_TRUNK_ID,
            sip_number=SIP_NUMBER,
            sip_call_to=SIP_CALL_TO,
            room_name=ROOM_NAME,
            participant_identity=PARTICIPANT_IDENTITY,
            participant_name=PARTICIPANT_NAME,
            wait_until_answered=True,
        )

        resp = await lk.sip.create_sip_participant(req)
        print(resp)
    finally:
        await lk.aclose()

asyncio.run(main())
