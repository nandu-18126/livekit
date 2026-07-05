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
logger = logging.getLogger("interview-editable-agent")

RESULTS_PATH = "interview_editable_collected_data.json"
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
    work_experience: str | None,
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
    if "not interested" in text:
        return False
    if "don't start" in text or "do not start" in text:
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


def extract_correction(value: str) -> tuple[str, str] | None:
    text = clean_text(value)
    patterns = [
        r"\b(?:change|update|correct|fix|replace)\s+(?:my\s+)?(?P<field>phone number|phone|mobile|work experience|experience|job experience)\s*(?:to|as|is)?\s+(?P<value>.+)",
        r"\b(?:actually|sorry|no|nope)[,.]?\s+(?:my\s+)?(?P<field>phone number|phone|mobile|work experience|experience|job experience)\s+(?:is|should be|is actually)\s+(?P<value>.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            field = match.group("field").lower()
            value = match.group("value").strip(" .,!?:;")
            if field in {"phone", "phone number", "mobile"}:
                return "phone_number", value
            return "work_experience", value
    return None


class CollectorAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
            You are a friendly interviewer.
            Ask the user for their name, whether they are interested, and whether we can start the interview.
            If they agree to start the interview, collect the phone number first, then the work experience.
            """
        )
        self._step = "name"
        self.name: str | None = None
        self.interested: bool | None = None
        self.start_interview: bool | None = None
        self.phone_number: str | None = None
        self.work_experience: str | None = None

    async def on_enter(self):
        await say_or_print(self.session, "Hi, welcome. What is your name?")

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
        return result.user_input

    @function_tool
    async def collect_work_experience(self) -> str:
        class CollectWorkExperienceTask(AgentTask[str]):
            def __init__(self, chat_ctx=None):
                super().__init__(
                    instructions="Ask the candidate for their work experience.",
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
        return result

    async def on_user_turn_completed(self, turn_ctx, new_message):
        text = clean_text(new_message.text_content)

        if self._step == "name":
            name = clean_name(text)
            if not is_valid_name(name):
                await say_or_print(self.session, "Please tell me your name.")
                return
            self.name = name
            self._step = "interested"
            await say_or_print(self.session, "Are you interested in this opportunity? Please answer yes or no.")
            return

        if self._step == "interested":
            interested = parse_yes_no(text)
            if interested is None:
                await say_or_print(self.session, "Please answer yes or no. Are you interested in this opportunity?")
                return
            self.interested = interested
            self._step = "start_interview"
            await say_or_print(self.session, 'Can we start the interview? Please answer yes or no.')
            return

        if self._step == "start_interview":
            start_interview = parse_yes_no(text)
            if start_interview is None:
                await say_or_print(self.session, 'Can we start the interview? Please answer yes or no.')
                return

            self.start_interview = start_interview

            if self.interested and self.start_interview:
                await say_or_print(self.session, "Great. Let me collect your phone number first.")
                await self.collect_phone_number()
                await say_or_print(self.session, "Now I will collect your work experience.")
                await self.collect_work_experience()

            payload = build_payload(
                name=self.name or "unknown",
                interested=bool(self.interested),
                start_interview=bool(self.start_interview),
                phone_number=self.phone_number,
                work_experience=self.work_experience,
            )
            save_results(payload)
            print_results_to_terminal(payload)
            logger.info("Collected data: %s", json.dumps(payload))

            await say_or_print(
                self.session,
                "Thanks. I am handing this to the main agent now. You can change the data there if needed.",
            )
            self.session.update_agent(MainAgent(payload=payload))


class MainAgent(Agent):
    def __init__(self, payload: dict):
        super().__init__(
            instructions="""
            You are the main interview agent.
            Review the collected data and respond naturally.
            If the user asks to change the phone number or work experience, update the stored data.
            If the correction is unclear, ask which field should be changed.
            """
        )
        self.payload = payload

    async def on_enter(self):
        candidate = self.payload["candidate"]
        await say_or_print(
            self.session,
            (
                "I have your details: "
                f"name {candidate['name']}, "
                f"phone number {candidate['phone_number']}, "
                f"work experience {candidate['work_experience']}. "
                "If you want to change anything, just say what should be updated."
            ),
        )

    @function_tool
    async def update_candidate_data(self, field: str, value: str) -> str:
        field = field.strip().lower()
        value = value.strip()
        if field not in {"phone_number", "work_experience"}:
            return "Unknown field. Please update only phone_number or work_experience."

        self.payload["candidate"][field] = value
        save_results(self.payload)
        print_results_to_terminal(self.payload)
        logger.info("Updated collected data: %s", json.dumps(self.payload))
        return f"Updated {field}."

    async def on_user_turn_completed(self, turn_ctx, new_message):
        text = clean_text(new_message.text_content)

        if text.lower() in {"no", "nope", "nah", "done", "that's all", "thats all", "no changes"}:
            save_results(self.payload)
            print_results_to_terminal(self.payload)
            self.session.shutdown(drain=True)
            return

        correction = extract_correction(text)
        if correction is None:
            await say_or_print(self.session, "Tell me which field you want to change, like phone number or work experience.")
            return

        field, value = correction
        await self.update_candidate_data(field, value)
        await say_or_print(self.session, f"Updated your {field.replace('_', ' ')}. Anything else to change?")


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="interview-editable-agent")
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
        agent=CollectorAgent(),
        room=ctx.room,
    )


def main():
    cli.run_app(server)


if __name__ == "__main__":
    main()
