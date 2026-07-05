import json
import logging
import os
import re
from datetime import datetime, timezone

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    AgentTask,
    JobContext,
    JobProcess,
    cli,
    inference,
)
from livekit.agents.beta.workflows.dtmf_inputs import GetDtmfTask
from livekit.agents.llm import function_tool
from livekit.plugins import cartesia, deepgram, sarvam, silero
from livekit.plugins.openai import LLM


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("interview-agent")

RESULTS_PATH = "interview_phone_collected_data.json"
ENABLE_TTS = os.getenv("ENABLE_TTS", "1").lower() not in {"0", "false", "no"}


def save_results(results: dict) -> None:
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def print_results_to_terminal(results: dict) -> None:
    print("\n===== Data Passed To Main Agent =====")
    print(json.dumps(results, indent=2))
    print("====================================\n", flush=True)


def build_payload(
    *,
    name: str,
    interested: bool,
    start_interview: bool,
    phone_number: str | None,
    work_experience: str | None = None,
    error: str | None = None,
) -> dict:
    payload = {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "candidate": {
            "name": name,
            "interested": interested,
            "start_interview": start_interview,
            "phone_number": phone_number,
            "work_experience": work_experience,
        },
    }
    if error is not None:
        payload["error"] = error
    return payload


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

    if provider == "cartesia" and os.getenv("CARTESIA_API_KEY"):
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

    await session.say(text, allow_interruptions=False, add_to_chat_ctx=False)


def parse_yes_no(value: str) -> bool | None:
    text = value.strip().lower().strip(" .,!?:;")
    text = re.sub(r"\s+", " ", text)
    if "not interested" in text:
        return False
    if "not start" in text or "don't start" in text:
        return False
    if text in {"yes", "yeah", "yep", "sure", "ok", "okay", "interested"}:
        return True
    if text.startswith(("yes ", "yeah ", "yep ", "sure ", "ok ", "okay ")):
        return True
    if "i am interested" in text or "i'm interested" in text:
        return True
    if "can we start the interview" in text or "start the interview" in text:
        return True
    if text in {"no", "nope", "nah"}:
        return False
    if text.startswith(("no ", "nope ", "nah ")):
        return False
    return None


def clean_text(value: str) -> str:
    return value.strip(" .,!?:;")


def clean_name(value: str) -> str:
    text = clean_text(value)
    text = re.sub(r"^(hello|hi)[,.]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(my name is|i am|i'm|this is)\s+", "", text, flags=re.IGNORECASE)
    return clean_text(text)


def is_placeholder(value: str) -> bool:
    text = value.strip().lower().strip(" .,!?:;")
    return text in {
        "",
        "hello",
        "hello?",
        "hi",
        "can you hear me",
        "are you there",
        "okay",
        "ok",
        "repeat",
    }


def is_valid_name(value: str) -> bool:
    text = clean_name(value)
    if is_placeholder(text):
        return False
    if parse_yes_no(text) is not None:
        return False
    return len(text) >= 2


class CustomerServiceAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
            You are a friendly interviewer.

            Strict flow:
            1. Greet the user.
            2. Ask their name.
            3. Ask if they are interested.
            4. Ask: "Can we start the interview?"
            5. Only after the user clearly says yes to starting the interview,
               call `collect_phone_number`.
            6. After `collect_phone_number` finishes, and only then, call `collect_work_experience`.
            7. Do not call `collect_work_experience` before `collect_phone_number` has completed.
            8. Do not ask for the phone number or work experience yourself.
            9. Do not call either tool until the user has agreed to start the interview.

            If the user says no at any point, politely stop and do not call any tool.
            """
        )
        self.phone_number: str | None = None
        self.work_experience: str | None = None

    @function_tool
    async def collect_phone_number(self) -> str:
        task = GetDtmfTask(
            num_digits=10,
            chat_ctx=self.chat_ctx,
            ask_for_confirmation=True,
            extra_instructions="Please provide your 10-digit phone number.",
        )
        result = await task
        self.phone_number = result.user_input

        payload = {
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "candidate": {
                "phone_number": self.phone_number,
                "work_experience": self.work_experience,
            },
        }
        save_results(payload)
        print_results_to_terminal(payload)
        logger.info("Collected phone number data: %s", json.dumps(payload))

        return result.user_input

    @function_tool
    async def collect_work_experience(self) -> str:
        class CollectWorkExperienceTask(AgentTask[str]):
            def __init__(self, chat_ctx=None):
                super().__init__(
                    instructions="Ask for the candidate's work experience.",
                    chat_ctx=chat_ctx,
                    llm=None,
                )

            async def on_enter(self):
                await say_or_print(self.session, "Please tell me about your work experience.")

            async def on_user_turn_completed(self, turn_ctx, new_message):
                experience = clean_text(new_message.text_content)
                if len(experience) < 2:
                    await say_or_print(self.session, "Please tell me about your work experience.")
                    return
                self.complete(experience)

        task = CollectWorkExperienceTask(chat_ctx=self.chat_ctx)
        result = await task
        self.work_experience = result

        payload = {
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "candidate": {
                "phone_number": self.phone_number,
                "work_experience": self.work_experience,
            },
        }
        save_results(payload)
        print_results_to_terminal(payload)
        logger.info("Collected work experience data: %s", json.dumps(payload))

        return result


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="interview-agent")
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


def main():
    cli.run_app(server)


if __name__ == "__main__":
    main()
