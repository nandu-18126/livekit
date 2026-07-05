import json
import logging
import os
import re
import sys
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
from livekit.agents.beta.workflows import TaskCompletedEvent, TaskGroup
from livekit.plugins import deepgram, silero
from livekit.plugins.openai import LLM

# -------------------------------
# Load ENV
# -------------------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("interview-data-agent")

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
LLM_API_KEY = os.getenv("GROQ_API_KEY")
RESULTS_PATH = "collected_data.json"
DISABLE_TTS = os.getenv("DISABLE_TTS", "0").lower() in {"1", "true", "yes"}
QUESTION_NAME = "Hi! What is your name?"
QUESTION_EMAIL = "What is your email address?"
QUESTION_PHONE = "What is your phone number?"
QUESTION_CONSENT = "Do you consent to this call being recorded? Please answer yes or no."
QUESTION_INTEREST = "Are you interested in this job opportunity? Please answer yes or no."
QUESTION_LOCATION = "What is your current location?"
QUESTION_BY_TASK_ID = {
    "name": QUESTION_NAME,
    "email": QUESTION_EMAIL,
    "phone_number": QUESTION_PHONE,
    "recording_consent": QUESTION_CONSENT,
    "interested": QUESTION_INTEREST,
    "location": QUESTION_LOCATION,
}
TASK_LABELS = {
    "name": "name",
    "email": "email address",
    "phone_number": "phone number",
    "recording_consent": "recording consent",
    "interested": "interest answer",
    "location": "location",
}
TASK_UPDATE_MESSAGES = {
    "name": "Sure, I updated your name to {value}.",
}
NUMBER_WORDS = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
FIELD_ALIASES = {
    "name": "name",
    "email": "email",
    "email address": "email",
    "mail": "email",
    "phone": "phone_number",
    "phone number": "phone_number",
    "mobile": "phone_number",
    "mobile number": "phone_number",
    "number": "phone_number",
    "recording consent": "recording_consent",
    "consent": "recording_consent",
    "permission": "recording_consent",
    "interest": "interested",
    "interested": "interested",
    "job interest": "interested",
    "location": "location",
    "current location": "location",
    "city": "location",
}
FIELD_PATTERN = "|".join(
    re.escape(alias) for alias in sorted(FIELD_ALIASES, key=len, reverse=True)
)


class NotInterested(Exception):
    """Raised to stop the task group before asking location."""


def is_placeholder(value: str) -> bool:
    text = value.strip().lower()
    return text in {
        "",
        "awaiting response",
        "unknown",
        "none",
        "n/a",
        "hello",
        "hello?",
        "hi",
    } or text in {"my name is", "i am", "i'm", "this is"}


def is_repeat_request(value: str) -> bool:
    text = value.strip().lower().strip(" .,!?:;")
    return text in {
        "repeat",
        "can you repeat",
        "please repeat",
        "repeat that",
        "say again",
        "say that again",
        "what",
        "what was that",
        "i didn't hear",
        "i did not hear",
        "can you say again",
    }


def clean_name(value: str) -> str:
    text = value.strip()
    text = re.sub(r"^(hello|hi)[,.]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(my name is|i am|i'm|this is)\s+", "", text, flags=re.IGNORECASE)
    return text.strip(" .,!?:;")


def clean_email(value: str) -> str:
    text = value.strip().lower()
    text = re.sub(r"^(my email is|email is|it is)\s+", "", text, flags=re.IGNORECASE)
    text = text.replace(" at ", "@").replace(" dot ", ".")
    text = re.sub(r"\s+", "", text)
    return text.strip(" .,!?:;")


def clean_phone(value: str) -> str:
    text = value.strip()
    text = re.sub(r"^(my phone number is|phone number is|my number is|number is|it is)\s+", "", text, flags=re.IGNORECASE)
    digits = []
    repeat = 1

    for token in re.findall(r"\d+|[a-zA-Z]+", text.lower()):
        if token in {"double", "twice"}:
            repeat = 2
            continue
        if token in {"triple", "thrice"}:
            repeat = 3
            continue
        if token.isdigit():
            digits.append(token)
            repeat = 1
            continue
        if token in NUMBER_WORDS:
            digits.append(NUMBER_WORDS[token] * repeat)
            repeat = 1

    return "".join(digits)


def clean_location(value: str) -> str:
    text = value.strip()
    text = re.sub(r"^(my location is|i am in|i'm in|i live in|location is)\s+", "", text, flags=re.IGNORECASE)
    return text.strip(" .,!?:;")


def is_valid_email(value: str) -> bool:
    return re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value) is not None


def is_valid_phone(value: str) -> bool:
    return 7 <= len(value) <= 15


def is_invalid_location(value: str) -> bool:
    text = value.strip().lower().strip(" .,!?:;")
    return (
        is_placeholder(value)
        or is_repeat_request(value)
        or text in {"yes", "no", "next", "ok", "okay"}
        or "interested" in text
    )


def parse_yes_no(value: str) -> bool | None:
    text = value.strip().lower().strip(" .,!?:;")
    text = re.sub(r"\s+", " ", text)
    if "not interested" in text:
        return False
    if text in {"yes", "yeah", "yep", "sure", "ok", "okay", "right", "correct"}:
        return True
    if text.startswith(("yes ", "yeah ", "yep ", "sure ", "ok ", "okay ", "right ", "correct ")):
        return True
    if "i'm interested" in text or "i am interested" in text or "interested in the job" in text:
        return True
    if "i consent" in text or "i agree" in text:
        return True
    if text in {"no", "nope"}:
        return False
    if text.startswith(("no ", "nope ")):
        return False
    if "do not consent" in text or "don't consent" in text or "i disagree" in text:
        return False
    return None


def extract_correction(value: str) -> tuple[str, str] | None:
    text = value.strip().strip(" .,!?:;")
    patterns = [
        rf"\b(?:change|update|correct|fix|replace)\s+(?:my\s+)?(?P<field>{FIELD_PATTERN})\s*(?:to|as|is|it is)?\s+(?P<new_value>.+)",
        rf"\b(?:my\s+)?(?P<field>{FIELD_PATTERN})\s+(?:should be|is actually|is wrong it is|is wrong, it is)\s+(?P<new_value>.+)",
        rf"\b(?:actually|sorry|no|nope)[,.]?\s+(?:my\s+)?(?P<field>{FIELD_PATTERN})\s+(?:is|is actually|should be)\s+(?P<new_value>.+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            task_id = FIELD_ALIASES[match.group("field").lower()]
            new_value = match.group("new_value").strip(" .,!?:;")
            if new_value:
                return task_id, new_value

    return None


def clean_and_validate_task_value(task_id: str, value: str) -> str | bool | None:
    if task_id == "name":
        name = clean_name(value)
        return None if is_placeholder(name) else name
    if task_id == "email":
        email = clean_email(value)
        return email if is_valid_email(email) else None
    if task_id == "phone_number":
        phone = clean_phone(value)
        return phone if is_valid_phone(phone) else None
    if task_id == "recording_consent":
        return parse_yes_no(value)
    if task_id == "interested":
        return parse_yes_no(value)
    if task_id == "location":
        location = clean_location(value)
        return None if is_invalid_location(location) else location

    return None


class CorrectionAwareTask:
    task_id: str
    question: str
    collected_results: dict

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    async def handle_correction(self, value: str) -> bool:
        correction = extract_correction(value)
        if correction is None:
            return False

        task_id, raw_value = correction
        cleaned_value = clean_and_validate_task_value(task_id, raw_value)
        if cleaned_value is None:
            await self.session.say(
                f"I could not understand the new {TASK_LABELS[task_id]}. {self.question}",
                allow_interruptions=False,
                add_to_chat_ctx=False,
            )
            return True

        self.collected_results[task_id] = cleaned_value
        if task_id == "interested" and cleaned_value is False:
            raise NotInterested()

        if task_id == self.task_id:
            self.complete(cleaned_value)
            return True

        update_message = TASK_UPDATE_MESSAGES.get(
            task_id,
            f"Sure, I updated your {TASK_LABELS[task_id]}.",
        ).format(value=cleaned_value)
        await self.session.say(
            f"{update_message} {self.question}",
            allow_interruptions=False,
            add_to_chat_ctx=False,
        )
        return True


# -------------------------------
# TASK: Collect Name
# -------------------------------
class CollectName(CorrectionAwareTask, AgentTask[str]):
    task_id = "name"
    question = QUESTION_NAME

    def __init__(self, chat_ctx=None, collected_results=None):
        self.collected_results = collected_results if collected_results is not None else {}
        super().__init__(
            instructions="""
            Ask only this question: "Hi! What is your name?"
            Wait for the user's answer.
            """,
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await self.session.say(QUESTION_NAME, allow_interruptions=False, add_to_chat_ctx=False)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_correction(new_message.text_content):
            return

        if is_repeat_request(new_message.text_content):
            await self.session.say(QUESTION_NAME, allow_interruptions=False, add_to_chat_ctx=False)
            return

        name = clean_name(new_message.text_content)
        if is_placeholder(name):
            await self.session.say(QUESTION_NAME, allow_interruptions=False, add_to_chat_ctx=False)
            return

        self.complete(name)


# -------------------------------
# TASK: Collect Email
# -------------------------------
class CollectEmail(CorrectionAwareTask, AgentTask[str]):
    task_id = "email"
    question = QUESTION_EMAIL

    def __init__(self, chat_ctx=None, collected_results=None):
        self.collected_results = collected_results if collected_results is not None else {}
        super().__init__(
            instructions=f'Ask only this question: "{QUESTION_EMAIL}" Wait for the user answer.',
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await self.session.say(QUESTION_EMAIL, allow_interruptions=False, add_to_chat_ctx=False)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_correction(new_message.text_content):
            return

        if is_repeat_request(new_message.text_content):
            await self.session.say(QUESTION_EMAIL, allow_interruptions=False, add_to_chat_ctx=False)
            return

        email = clean_email(new_message.text_content)
        if not is_valid_email(email):
            await self.session.say(QUESTION_EMAIL, allow_interruptions=False, add_to_chat_ctx=False)
            return

        self.complete(email)


# -------------------------------
# TASK: Collect Phone
# -------------------------------
class CollectPhone(CorrectionAwareTask, AgentTask[str]):
    task_id = "phone_number"
    question = QUESTION_PHONE

    def __init__(self, chat_ctx=None, collected_results=None):
        self.collected_results = collected_results if collected_results is not None else {}
        super().__init__(
            instructions=f'Ask only this question: "{QUESTION_PHONE}" Wait for the user answer.',
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await self.session.say(QUESTION_PHONE, allow_interruptions=False, add_to_chat_ctx=False)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_correction(new_message.text_content):
            return

        if is_repeat_request(new_message.text_content):
            await self.session.say(QUESTION_PHONE, allow_interruptions=False, add_to_chat_ctx=False)
            return

        phone = clean_phone(new_message.text_content)
        if not is_valid_phone(phone):
            await self.session.say(QUESTION_PHONE, allow_interruptions=False, add_to_chat_ctx=False)
            return

        self.complete(phone)


# -------------------------------
# TASK: Collect Consent
# -------------------------------
class CollectConsent(CorrectionAwareTask, AgentTask[bool]):
    task_id = "recording_consent"
    question = QUESTION_CONSENT

    def __init__(self, chat_ctx=None, collected_results=None):
        self.collected_results = collected_results if collected_results is not None else {}
        super().__init__(
            instructions=f'Ask only this question: "{QUESTION_CONSENT}" Wait for yes or no.',
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await self.session.say(QUESTION_CONSENT, allow_interruptions=False, add_to_chat_ctx=False)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_correction(new_message.text_content):
            return

        if is_repeat_request(new_message.text_content):
            await self.session.say(QUESTION_CONSENT, allow_interruptions=False, add_to_chat_ctx=False)
            return

        consent = parse_yes_no(new_message.text_content)
        if consent is None:
            await self.session.say(QUESTION_CONSENT, allow_interruptions=False, add_to_chat_ctx=False)
            return

        self.complete(consent)


# -------------------------------
# TASK: Check Interest
# -------------------------------
class CheckInterest(CorrectionAwareTask, AgentTask[bool]):
    task_id = "interested"
    question = QUESTION_INTEREST

    def __init__(self, chat_ctx=None, collected_results=None):
        self.collected_results = collected_results if collected_results is not None else {}
        super().__init__(
            instructions="""
            Ask only this question:
            "Are you interested in this job opportunity? Please answer yes or no."
            Wait for the user's answer.
            """,
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await self.session.say(QUESTION_INTEREST, allow_interruptions=False, add_to_chat_ctx=False)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_correction(new_message.text_content):
            return

        if is_repeat_request(new_message.text_content):
            await self.session.say(QUESTION_INTEREST, allow_interruptions=False, add_to_chat_ctx=False)
            return

        interested = parse_yes_no(new_message.text_content)
        if interested is None:
            await self.session.say(QUESTION_INTEREST, allow_interruptions=False, add_to_chat_ctx=False)
            return

        self.complete(interested)


# -------------------------------
# TASK: Collect Location
# -------------------------------
class CollectLocation(CorrectionAwareTask, AgentTask[str]):
    task_id = "location"
    question = QUESTION_LOCATION

    def __init__(self, chat_ctx=None, collected_results=None):
        self.collected_results = collected_results if collected_results is not None else {}
        super().__init__(
            instructions="""
            Ask only this question:
            "What is your current location?"
            Wait for the user's answer.
            """,
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await self.session.say(QUESTION_LOCATION, allow_interruptions=False, add_to_chat_ctx=False)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_correction(new_message.text_content):
            return

        if is_repeat_request(new_message.text_content):
            await self.session.say(QUESTION_LOCATION, allow_interruptions=False, add_to_chat_ctx=False)
            return

        location = clean_location(new_message.text_content)
        if is_invalid_location(location):
            await self.session.say(QUESTION_LOCATION, allow_interruptions=False, add_to_chat_ctx=False)
            return

        self.complete(location)


def save_results(results: dict):
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


# -------------------------------
# MAIN AGENT
# -------------------------------
class InterviewAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="You are a polite interview assistant."
        )

    async def on_enter(self):
        completed_results = {}

        async def on_task_completed(event: TaskCompletedEvent) -> None:
            completed_results[event.task_id] = event.result
            if event.task_id == "name":
                await self.session.say(
                    f"Nice to meet you, {event.result}.",
                    allow_interruptions=False,
                    add_to_chat_ctx=False,
                )
            if event.task_id == "interested" and event.result is False:
                raise NotInterested()

        task_group = TaskGroup(
            chat_ctx=self.chat_ctx,
            summarize_chat_ctx=False,
            on_task_completed=on_task_completed,
        )
        task_group.add(
            lambda: CollectName(collected_results=completed_results),
            id="name",
            description="Collects the candidate's name",
        )
        task_group.add(
            lambda: CollectEmail(collected_results=completed_results),
            id="email",
            description="Collects the candidate's email address",
        )
        task_group.add(
            lambda: CollectPhone(collected_results=completed_results),
            id="phone_number",
            description="Collects the candidate's phone number",
        )
        task_group.add(
            lambda: CollectConsent(collected_results=completed_results),
            id="recording_consent",
            description="Checks recording consent",
        )
        task_group.add(
            lambda: CheckInterest(collected_results=completed_results),
            id="interested",
            description="Checks if the candidate is interested in the job",
        )
        task_group.add(
            lambda: CollectLocation(collected_results=completed_results),
            id="location",
            description="Collects current location when the candidate is interested",
        )

        try:
            task_results = (await task_group).task_results
            task_results = {**task_results, **completed_results}
        except NotInterested:
            task_results = completed_results

        interested = task_results["interested"]

        payload = {
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "candidate": {
                "name": task_results["name"],
                "email": task_results["email"],
                "phone_number": task_results["phone_number"],
                "recording_consent": task_results["recording_consent"],
                "interested": interested,
                "location": task_results.get("location"),
            },
        }
        save_results(payload)
        logger.info("Collected structured data: %s", json.dumps(payload))

        if interested:
            await self.session.say(
                "Thank you. My team will reach out to you.",
                allow_interruptions=False,
                add_to_chat_ctx=False,
            )
        else:
            await self.session.say(
                "Thank you for your time.",
                allow_interruptions=False,
                add_to_chat_ctx=False,
            )

        self.session.shutdown(drain=True)


# -------------------------------
# RUN AGENT
# -------------------------------
server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="interview-voice-agent")
async def entrypoint(ctx: JobContext):
    tts = None
    if not DISABLE_TTS:
        tts = inference.TTS(
            os.getenv("TTS_MODEL", "cartesia/sonic-3"),
            voice=os.getenv("CARTESIA_VOICE", "e8e5fffb-252c-436d-b842-8879b84445b6"),
        )
        logger.info("TTS enabled")
    else:
        logger.info("TTS disabled by DISABLE_TTS")

    session = AgentSession(
        stt=deepgram.STT(
            model="nova-3",
            language="en-US",
            interim_results=True,
            punctuate=True,
            api_key=DEEPGRAM_API_KEY,
        ),
        llm=LLM(
            model="llama-3.3-70b-versatile",
            api_key=LLM_API_KEY,
            base_url="https://api.groq.com/openai/v1",
        ),
        tts=tts,
        vad=ctx.proc.userdata["vad"],
    )

    if DISABLE_TTS:
        session.output.set_audio_enabled(False)

    await session.start(
        agent=InterviewAgent(),
        room=ctx.room,
    )


def main():
    if len(sys.argv) == 1:
        sys.argv.append("dev")

    cli.run_app(server)


if __name__ == "__main__":
    main()
