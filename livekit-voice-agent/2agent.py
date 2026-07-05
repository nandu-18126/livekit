import json
import asyncio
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
from livekit.agents.beta.workflows import GetAddressTask, GetEmailTask, TaskGroup
from livekit.agents.beta.workflows.dtmf_inputs import GetDtmfTask
from livekit.agents.llm import ToolError, function_tool
from livekit.plugins import cartesia, deepgram, sarvam, silero
from livekit.plugins.openai import LLM


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("two-agent-flow")

RESULTS_PATH = "two_agent_collected_data.json"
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


async def say_or_print(session: AgentSession, text: str) -> None:
    if not ENABLE_TTS:
        print(f"\nAgent: {text}\n", flush=True)
        return

    await session.say(text, allow_interruptions=False, add_to_chat_ctx=False)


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


class CollectName(AgentTask[str]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="Ask the candidate for their name.",
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await say_or_print(self.session, "Hi, welcome. What is your name?")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        name = clean_name(new_message.text_content)
        if not is_valid_name(name):
            await say_or_print(self.session, "Please tell me your name.")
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
        await say_or_print(self.session, "Are you interested in this opportunity? Please answer yes or no.")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        interested = parse_yes_no(new_message.text_content)
        if interested is None:
            await say_or_print(self.session, "Please answer yes or no. Are you interested in this opportunity?")
            return
        self.complete(interested)

    @function_tool
    async def interested(self):
        self.complete(True)

    @function_tool
    async def not_interested(self):
        self.complete(False)


class CollectLocation(AgentTask[str]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="Ask for the candidate's current location.",
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await say_or_print(self.session, "What is your current location?")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        location = clean_text(new_message.text_content)
        if not is_valid_location(location):
            await say_or_print(self.session, "What is your current location?")
            return
        self.complete(location)


class CollectNoticePeriod(AgentTask[str]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="Ask for notice period.",
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await say_or_print(self.session, "What is your notice period?")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        notice = clean_text(new_message.text_content)
        if not is_valid_notice(notice):
            await say_or_print(self.session, "Please tell me your notice period, for example immediate or thirty days.")
            return
        self.complete(notice)


class CollectSalary(AgentTask[str]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="Ask for expected salary.",
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await say_or_print(self.session, "What is your expected salary?")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        salary = clean_text(new_message.text_content)
        if not is_valid_salary(salary):
            await say_or_print(self.session, "What is your expected salary?")
            return
        self.complete(salary)


class MainAgent(Agent):
    def __init__(self, payload: dict):
        super().__init__(instructions="You are a friendly hiring assistant.")
        self.payload = payload

    async def on_enter(self):
        candidate = self.payload["candidate"]
        if candidate["interested"]:
            await say_or_print(
                self.session,
                (
                    "Thank you. I have your email address, phone number, address, location as "
                    f"{candidate['location']}, notice period as {candidate['notice_period']}, "
                    f"and expected salary as {candidate['expected_salary']}. "
                    "Our team will get back to you soon."
                ),
            )
        else:
            await say_or_print(
                self.session,
                "No problem at all. Thank you for your time, and all the best for your career ahead.",
            )

        save_results(self.payload)
        print_results_to_terminal(self.payload)
        logger.info("Collected hiring data: %s", json.dumps(self.payload))
        self.session.shutdown(drain=True)


class CollectorAgent(Agent):
    def __init__(self):
        super().__init__(instructions="You collect hiring details and then hand off to the main agent.")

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
            lambda: CollectLocation(chat_ctx=self.chat_ctx),
            id="location",
            description="Candidate location",
        )
        task_group.add(
            lambda: CollectNoticePeriod(chat_ctx=self.chat_ctx),
            id="notice_period",
            description="Notice period",
        )
        task_group.add(
            lambda: CollectSalary(chat_ctx=self.chat_ctx),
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

            if not interested:
                payload = build_candidate_payload(
                    name=name,
                    interested=False,
                    email=None,
                    address=None,
                    phone_number=None,
                    location=None,
                    notice_period=None,
                    expected_salary=None,
                )
                self.session.update_agent(MainAgent(payload=payload))
                return

            collected_results = {"name": name, "interested": interested}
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
            await say_or_print(self.session, "Thanks. I am transferring you to the main agent now.")
            self.session.update_agent(MainAgent(payload=payload))
        except asyncio.CancelledError:
            logger.info("Collector flow was cancelled before handoff.")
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
            save_results(payload)
            print_results_to_terminal(payload)
            raise
        except Exception as exc:
            logger.exception("Collector flow failed")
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
                    error=str(exc),
            )
            save_results(payload)
            print_results_to_terminal(payload)
            self.session.update_agent(MainAgent(payload=payload))


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="two-agent-flow")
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
