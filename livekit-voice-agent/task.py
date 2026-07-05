import json
import logging
import os
import re
from datetime import datetime, timezone
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentTask,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    inference,
)

from livekit.agents.llm import ToolError, function_tool
from livekit.plugins import cartesia, deepgram, sarvam, silero
from livekit.plugins.openai import LLM


# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("consent-agent")

RESULTS_PATH = "task_collected_data.json"
ENABLE_TTS = os.getenv("ENABLE_TTS", "1").lower() not in {"0", "false", "no"}


def save_results(results: dict) -> None:
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def print_results_to_terminal(results: dict) -> None:
    print("\n===== Data Passed To Main Agent =====")
    print(json.dumps(results, indent=2))
    print("====================================\n", flush=True)


def build_payload(recording_consent: bool | None) -> dict:
    return {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "candidate": {
            "recording_consent": recording_consent,
        },
    }


def build_tts():
    if not ENABLE_TTS:
        logger.warning("ENABLE_TTS is disabled, so the agent will not speak audio.")
        return None

    provider = os.getenv("TTS_PROVIDER", "auto").strip().lower()

    if provider in {"auto", "sarvam"} and os.getenv("SARVAM_API_KEY"):
        logger.info("Using Sarvam TTS plugin.")
        return sarvam.TTS(
            api_key=os.getenv("SARVAM_API_KEY"),
            target_language_code=os.getenv("SARVAM_TTS_LANGUAGE", "en-IN"),
            model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v2"),
            speaker=os.getenv("SARVAM_TTS_SPEAKER", "anushka"),
        )

    if provider in {"auto", "deepgram"} and os.getenv("DEEPGRAM_API_KEY"):
        logger.info("Using Deepgram TTS plugin.")
        return deepgram.TTS(
            api_key=os.getenv("DEEPGRAM_API_KEY"),
            model=os.getenv("DEEPGRAM_TTS_MODEL", "aura-2-andromeda-en"),
        )

    if provider in {"cartesia"} and os.getenv("CARTESIA_API_KEY"):
        logger.info("Using Cartesia TTS plugin.")
        return cartesia.TTS(
            api_key=os.getenv("CARTESIA_API_KEY"),
            model=os.getenv("CARTESIA_MODEL", "sonic-3"),
            voice=os.getenv("CARTESIA_VOICE", "e8e5fffb-252c-436d-b842-8879b84445b6"),
        )

    logger.info("Using LiveKit inference TTS.")
    return inference.TTS(
        os.getenv("TTS_MODEL", "cartesia/sonic-3"),
        voice=os.getenv("CARTESIA_VOICE", "e8e5fffb-252c-436d-b842-8879b84445b6"),
    )


async def say_or_print(session: AgentSession, text: str) -> None:
    if not ENABLE_TTS:
        print(f"\nAgent: {text}\n", flush=True)
        return

    await session.say(
        text,
        allow_interruptions=False,
        add_to_chat_ctx=False,
    )


def parse_yes_no(value: str) -> bool | None:
    text = value.strip().lower().strip(" .,!?:;")
    text = re.sub(r"\s+", " ", text)
    if text in {"yes", "yeah", "yep", "sure", "ok", "okay", "i agree"}:
        return True
    if text.startswith(("yes ", "yeah ", "yep ", "sure ", "ok ", "okay ")):
        return True
    if "i consent" in text or "i agree" in text:
        return True
    if text in {"no", "nope", "nah"}:
        return False
    if text.startswith(("no ", "nope ", "nah ")):
        return False
    if "do not consent" in text or "don't consent" in text:
        return False
    return None


# -------------------------------
# 🔹 Task: Collect Consent
# -------------------------------
class CollectConsent(AgentTask[bool]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="""
            Ask for recording consent and get a clear yes or no answer.
            Be polite and professional.
            """,
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await say_or_print(
            self.session,
            "Hello, welcome. I am your customer service assistant. Before we begin, may I record this call for quality and training purposes? You can say yes or no.",
        )

    async def on_user_turn_completed(self, turn_ctx, new_message):
        consent = parse_yes_no(new_message.text_content)
        if consent is None:
            await say_or_print(
                self.session,
                "Please answer yes or no. May I record this call?",
            )
            return

        self.complete(consent)

    @function_tool
    async def consent_given(self):
        self.complete(True)

    @function_tool
    async def consent_denied(self):
        self.complete(False)


# -------------------------------
# 🔹 Agent
# -------------------------------
class CustomerServiceAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="You are a friendly customer service representative."
        )

    async def on_enter(self):

        # 👉 Run the task
        try:
            consent = await CollectConsent(chat_ctx=self.chat_ctx)
        except ToolError as exc:
            if "cancelled" in str(exc).lower():
                logger.info("Consent task was cancelled during shutdown.")
                payload = build_payload(None)
                save_results(payload)
                print_results_to_terminal(payload)
                return
            raise
        # 👉 Decide based on result
        if consent:
            await say_or_print(
                self.session,
                "Thank you for your consent. How can I assist you today?",
            )
            payload = build_payload(consent)
            save_results(payload)
            print_results_to_terminal(payload)
            logger.info("Collected consent data: %s", json.dumps(payload))
            self.session.shutdown(drain=True)
        else:
            await say_or_print(
                self.session,
                "I understand. Without consent, I cannot proceed. Ending the call now.",
            )

            payload = build_payload(consent)
            save_results(payload)
            print_results_to_terminal(payload)
            logger.info("Collected consent data: %s", json.dumps(payload))
            self.session.shutdown(drain=True)


# -------------------------------
# 🔹 Server Setup
# -------------------------------
server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


# -------------------------------
# 🔹 Entry Point
# -------------------------------
@server.rtc_session(agent_name="consent-agent")
async def entrypoint(ctx: JobContext):
    session = AgentSession(
        stt=deepgram.STT(
            model="nova-3",
            language="en-US",
            api_key=os.getenv("DEEPGRAM_API_KEY"),
        ),
        llm=LLM(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        ),
        tts=build_tts(),
        vad=ctx.proc.userdata["vad"],
        turn_handling={
            "interruption": {"enabled": False},
            "preemptive_generation": {"enabled": False},
        },
    )

    await session.start(
        agent=CustomerServiceAgent(),
        room=ctx.room,
    )


# -------------------------------
# 🔹 Run App
# -------------------------------
def main():
    cli.run_app(server)


if __name__ == "__main__":
    main()
