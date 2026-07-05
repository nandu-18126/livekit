import json
import asyncio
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
from livekit.agents.beta.workflows import GetAddressTask, GetEmailTask, TaskGroup
from livekit.agents.beta.workflows.dtmf_inputs import GetDtmfTask
from livekit.agents.llm import function_tool
from livekit.plugins import cartesia, deepgram, sarvam, silero
from livekit.plugins.openai import LLM


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hiring-task-agent")

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
LLM_API_KEY = os.getenv("GROQ_API_KEY")
RESULTS_PATH = "hiring_collected_data.json"
ENABLE_TTS = os.getenv("ENABLE_TTS", "1").lower() not in {"0", "false", "no"}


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


def parse_yes_no(value: str) -> bool | None:
    text = value.strip().lower().strip(" .,!?:;")
    text = re.sub(r"\s+", " ", text)
    if "not interested" in text:
        return False
    if text in {"yes", "yeah", "yep", "sure", "ok", "okay", "interested"}:
        return True
    if text.startswith(("yes ", "yeah ", "yep ", "sure ", "ok ", "okay ")):
        return True
    if "i am interested" in text or "i'm interested" in text:
        return True
    if text in {"no", "nope", "not interested"}:
        return False
    if text.startswith(("no ", "nope ")):
        return False
    return None


def clean_text(value: str) -> str:
    return value.strip(" .,!?:;")


def clean_name(value: str) -> str:
    text = clean_text(value)
    text = re.sub(r"^(hello|hi)[,.]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(my name is|i am|i'm|this is)\s+", "", text, flags=re.IGNORECASE)
    return clean_text(text)


def extract_name_correction(value: str) -> str | None:
    text = clean_text(value)
    patterns = [
        r"\b(?:change|update|correct|fix|replace)\s+(?:my\s+)?name\s*(?:to|as|is)?\s+(?P<name>.+)",
        r"\b(?:actually|sorry|no|nope)[,.]?\s+(?:my\s+)?name\s+(?:is|should be)\s+(?P<name>.+)",
        r"\b(?:my\s+)?name\s+(?:should be|is actually)\s+(?P<name>.+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            name = clean_name(match.group("name"))
            if is_valid_name(name):
                return name

    return None


def is_valid_name(value: str) -> bool:
    text = clean_name(value)
    if is_placeholder(text):
        return False
    if parse_yes_no(text) is not None:
        return False
    return len(text) >= 2


def is_valid_location(value: str) -> bool:
    text = clean_text(value)
    if is_placeholder(text):
        return False
    if parse_yes_no(text) is not None:
        return False
    return len(text) >= 2


def is_valid_notice(value: str) -> bool:
    text = clean_text(value).lower()
    if is_placeholder(text):
        return False
    return bool(
        re.search(r"\b(immediate|serving|day|days|week|weeks|month|months)\b", text)
        or re.search(r"\d+", text)
    )


def is_valid_salary(value: str) -> bool:
    text = clean_text(value).lower()
    if is_placeholder(text):
        return False
    return bool(
        re.search(r"\d", text)
        or re.search(r"\b(lpa|lakhs?|lakh|crores?|k|thousand|salary|ctc|negotiable)\b", text)
    )


def save_results(results: dict) -> None:
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def print_results_to_terminal(results: dict) -> None:
    print("\n===== Data Passed To Main Agent =====")
    print(json.dumps(results, indent=2))
    print("====================================\n", flush=True)


def build_candidate_payload(
    *,
    name: str,
    interested: bool,
    email: str | None,
    address: str | None,
    phone_number: str | None,
    location: str | None,
    notice_period: str | None,
    expected_salary: str | None,
    error: str | None = None,
) -> dict:
    payload = {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "candidate": {
            "name": name,
            "interested": interested,
            "email": email,
            "address": address,
            "phone_number": phone_number,
            "location": location,
            "notice_period": notice_period,
            "expected_salary": expected_salary,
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


class CorrectionAwareTask:
    question: str
    collected_results: dict

    def __init__(self, *args, **kwargs):
        self.collected_results = kwargs.pop("collected_results", {})
        super().__init__(*args, **kwargs)

    async def handle_name_correction(self, value: str) -> bool:
        name = extract_name_correction(value)
        if name is None:
            return False

        self.collected_results["name"] = name
        await self.session.say(
            f"Sure, I changed your name to {name}. Let's move on. {self.question}",
            allow_interruptions=False,
            add_to_chat_ctx=False,
        )
        return True


class CollectName(AgentTask[str]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="Greet the candidate and ask for their name.",
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await self.session.say(
            "Hi, welcome. What is your name?",
            allow_interruptions=False,
            add_to_chat_ctx=False,
        )

    async def on_user_turn_completed(self, turn_ctx, new_message):
        name = clean_name(new_message.text_content)
        if not is_valid_name(name):
            await self.session.say(
                "Please tell me your name.",
                allow_interruptions=False,
                add_to_chat_ctx=False,
            )
            return
        self.complete(name)

    @function_tool
    async def set_name(self, name: str):
        name = clean_name(name)
        if is_valid_name(name):
            self.complete(name)


class CollectInterest(AgentTask[bool]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="Ask if the candidate is interested. Expect yes or no.",
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await self.session.say(
            "Are you interested in this opportunity? Please answer yes or no.",
            allow_interruptions=False,
            add_to_chat_ctx=False,
        )

    async def on_user_turn_completed(self, turn_ctx, new_message):
        interested = parse_yes_no(new_message.text_content)
        if interested is None:
            await self.session.say(
                "Please answer yes or no. Are you interested in this opportunity?",
                allow_interruptions=False,
                add_to_chat_ctx=False,
            )
            return
        self.complete(interested)

    @function_tool
    async def interested(self):
        self.complete(True)

    @function_tool
    async def not_interested(self):
        self.complete(False)


class CollectLocation(CorrectionAwareTask, AgentTask[str]):
    question = "What is your current location?"

    def __init__(self, chat_ctx=None, collected_results=None):
        super().__init__(
            instructions="Ask for candidate's current location.",
            chat_ctx=chat_ctx,
            llm=None,
            collected_results=collected_results or {},
        )

    async def on_enter(self):
        await self.session.say(
            self.question,
            allow_interruptions=False,
            add_to_chat_ctx=False,
        )

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_name_correction(new_message.text_content):
            return

        location = clean_text(new_message.text_content)
        if not is_valid_location(location):
            await self.session.say(
                self.question,
                allow_interruptions=False,
                add_to_chat_ctx=False,
            )
            return
        self.complete(location)

    @function_tool
    async def set_location(self, location: str):
        location = clean_text(location)
        if is_valid_location(location):
            self.complete(location)


class CollectNoticePeriod(CorrectionAwareTask, AgentTask[str]):
    question = "What is your notice period?"

    def __init__(self, chat_ctx=None, collected_results=None):
        super().__init__(
            instructions="Ask for notice period.",
            chat_ctx=chat_ctx,
            llm=None,
            collected_results=collected_results or {},
        )

    async def on_enter(self):
        await self.session.say(
            self.question,
            allow_interruptions=False,
            add_to_chat_ctx=False,
        )

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_name_correction(new_message.text_content):
            return

        notice = clean_text(new_message.text_content)
        if not is_valid_notice(notice):
            await self.session.say(
                "Please tell me your notice period, for example immediate or thirty days.",
                allow_interruptions=False,
                add_to_chat_ctx=False,
            )
            return
        self.complete(notice)

    @function_tool
    async def set_notice(self, notice: str):
        notice = clean_text(notice)
        if is_valid_notice(notice):
            self.complete(notice)


class CollectSalary(CorrectionAwareTask, AgentTask[str]):
    question = "What is your expected salary?"

    def __init__(self, chat_ctx=None, collected_results=None):
        super().__init__(
            instructions="Ask for expected salary.",
            chat_ctx=chat_ctx,
            llm=None,
            collected_results=collected_results or {},
        )

    async def on_enter(self):
        await self.session.say(
            self.question,
            allow_interruptions=False,
            add_to_chat_ctx=False,
        )

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if await self.handle_name_correction(new_message.text_content):
            return

        salary = clean_text(new_message.text_content)
        if not is_valid_salary(salary):
            await self.session.say(
                self.question,
                allow_interruptions=False,
                add_to_chat_ctx=False,
            )
            return
        self.complete(salary)

    @function_tool
    async def set_salary(self, salary: str):
        salary = clean_text(salary)
        if is_valid_salary(salary):
            self.complete(salary)


class HiringAgent(Agent):
    def __init__(self):
        super().__init__(instructions="You are a polite hiring assistant.")

    async def collect_interested_candidate_data(self, collected_results: dict) -> dict:
        task_group = TaskGroup(chat_ctx=self.chat_ctx, summarize_chat_ctx=False)
        task_group.add(
            lambda: GetEmailTask(
                chat_ctx=self.chat_ctx,
                require_confirmation=True,
                extra_instructions="Collect the candidate's email address for recruiter follow-up.",
            ),
            id="email",
            description="Candidate email address",
        )
        task_group.add(
            lambda: GetAddressTask(
                chat_ctx=self.chat_ctx,
                require_confirmation=True,
                extra_instructions=(
                    "Collect the candidate's complete current address. "
                    "Emphasize that accuracy is important for HR records."
                ),
            ),
            id="address",
            description="Candidate complete current address",
        )
        task_group.add(
            lambda: GetDtmfTask(
                num_digits=10,
                chat_ctx=self.chat_ctx.copy(
                    exclude_instructions=True,
                    exclude_function_call=True,
                ),
                ask_for_confirmation=True,
                extra_instructions=(
                    "Let the candidate know you'll record their 10-digit phone number "
                    "and that they can speak or dial it, then capture the digits."
                ),
            ),
            id="phone_number",
            description="Candidate 10-digit phone number",
        )
        task_group.add(
            lambda: CollectLocation(collected_results=collected_results),
            id="location",
            description="Candidate location",
        )
        task_group.add(
            lambda: CollectNoticePeriod(collected_results=collected_results),
            id="notice_period",
            description="Notice period",
        )
        task_group.add(
            lambda: CollectSalary(collected_results=collected_results),
            id="expected_salary",
            description="Expected salary",
        )

        results = await task_group
        data = results.task_results
        return {
            "name": collected_results["name"],
            "interested": True,
            "email": data["email"].email_address,
            "address": data["address"].address,
            "phone_number": data["phone_number"].user_input,
            "location": data["location"],
            "notice_period": data["notice_period"],
            "expected_salary": data["expected_salary"],
        }

    async def on_enter(self):
        payload: dict | None = None
        name: str | None = None
        interested: bool | None = None

        try:
            name = await CollectName(chat_ctx=self.chat_ctx)
            interested = await CollectInterest(chat_ctx=self.chat_ctx)
            collected_results = {
                "name": name,
                "interested": interested,
            }

            if not interested:
                payload = build_candidate_payload(
                    name=collected_results["name"],
                    interested=False,
                    email=None,
                    address=None,
                    phone_number=None,
                    location=None,
                    notice_period=None,
                    expected_salary=None,
                )
                await self.session.say(
                    "No problem at all. Thank you for your time, and all the best for your career ahead.",
                    allow_interruptions=False,
                    add_to_chat_ctx=False,
                )
                return

            try:
                candidate_data = await self.collect_interested_candidate_data(collected_results)
                payload = build_candidate_payload(
                    name=candidate_data["name"],
                    interested=True,
                    email=candidate_data["email"],
                    address=candidate_data["address"],
                    phone_number=candidate_data["phone_number"],
                    location=candidate_data["location"],
                    notice_period=candidate_data["notice_period"],
                    expected_salary=candidate_data["expected_salary"],
                )
                await self.session.say(
                    (
                        "Thank you. I have your email address, phone number, address, location as "
                        f"{payload['candidate']['location']}, notice period as {payload['candidate']['notice_period']}, "
                        f"and expected salary as {payload['candidate']['expected_salary']}. "
                        "Our team will get back to you soon."
                    ),
                    allow_interruptions=False,
                    add_to_chat_ctx=False,
                )
            except Exception as exc:
                logger.exception("Failed while collecting task group data")
                payload = build_candidate_payload(
                    name=collected_results["name"],
                    interested=True,
                    email=None,
                    address=None,
                    phone_number=None,
                    location=None,
                    notice_period=None,
                    expected_salary=None,
                    error=str(exc),
                )
                await self.session.say(
                    "Thank you. I captured the details I could. Our team will review the information and get back to you soon.",
                    allow_interruptions=False,
                    add_to_chat_ctx=False,
                )
        except asyncio.CancelledError:
            logger.info("Task group flow was cancelled before completion.")
            if payload is None:
                payload = build_candidate_payload(
                    name=name or "unknown",
                    interested=bool(interested) if interested is not None else False,
                    email=None,
                    address=None,
                    phone_number=None,
                    location=None,
                    notice_period=None,
                    expected_salary=None,
                    error="cancelled",
                )
            raise
        finally:
            if payload is None:
                payload = build_candidate_payload(
                    name=name or "unknown",
                    interested=bool(interested) if interested is not None else False,
                    email=None,
                    address=None,
                    phone_number=None,
                    location=None,
                    notice_period=None,
                    expected_salary=None,
                    error="no_payload",
                )

            save_results(payload)
            print_results_to_terminal(payload)
            logger.info("Collected hiring data: %s", json.dumps(payload))
            self.session.shutdown(drain=True)


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="hiring-task-agent")
async def entrypoint(ctx: JobContext):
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
        tts=build_tts(),
        vad=ctx.proc.userdata["vad"],
        turn_handling={
            "interruption": {"enabled": False},
            "preemptive_generation": {"enabled": False},
        },
    )

    await session.start(
        agent=HiringAgent(),
        room=ctx.room,
    )


def main():
    if len(sys.argv) == 1:
        sys.argv.append("dev")

    cli.run_app(server)


if __name__ == "__main__":
    main()
