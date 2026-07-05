import json
import logging
import os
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
from livekit.plugins import cartesia, deepgram, sarvam, silero
from livekit.plugins.openai import LLM


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("interview-salary-branch")

RESULTS_PATH = "interview_salary_branch_collected_data.json"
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
    error: str | None = None,
) -> dict:
    payload = {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "candidate": {
            "name": name,
            "interested": interested,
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
    text = value.strip().lower()
    if text in {"yes", "yeah", "yep", "sure", "ok", "okay", "i am interested", "interested"}:
        return True
    if text.startswith(("yes ", "yeah ", "yep ", "sure ", "ok ", "okay ")):
        return True
    if "i am interested" in text or "i'm interested" in text:
        return True
    if text in {"no", "nope", "nah"}:
        return False
    if text.startswith(("no ", "nope ", "nah ")):
        return False
    if "not interested" in text or "do not" in text or "don't" in text:
        return False
    return None


class CollectNameTask(AgentTask[str]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="Collect the user's name.",
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await say_or_print(self.session, "Hi, welcome. What is your name?")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        name = new_message.text_content.strip()
        if not name:
            await say_or_print(self.session, "I didn't catch that. What is your name?")
            return
        self.complete(name)


class CollectInterestTask(AgentTask[bool]):
    def __init__(self, chat_ctx=None):
        super().__init__(
            instructions="Ask whether the user is interested in the interview. Collect a yes or no answer.",
            chat_ctx=chat_ctx,
            llm=None,
        )

    async def on_enter(self):
        await say_or_print(self.session, "Thanks. Are you interested in this interview? Please answer yes or no.")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        interested = parse_yes_no(new_message.text_content)
        if interested is None:
            await say_or_print(self.session, "Please answer yes or no. Are you interested in this interview?")
            return
        self.complete(interested)


class CollectorAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
            Collect the user's name and interview interest using tasks.
            Ask each question only once unless the answer is unclear.
            After collecting both answers, hand off to the main agent.
           
            """
        )
        self.name: str | None = None
        self.interested: bool | None = None

    async def on_enter(self):
        name = await CollectNameTask(chat_ctx=self.chat_ctx)
        self.name = name.strip()

        interested = await CollectInterestTask(chat_ctx=self.chat_ctx)
        self.interested = interested
        payload = build_payload(
            name=self.name or "unknown",
            interested=interested,
        )
        save_results(payload)
        print_results_to_terminal(payload)
        logger.info("Collected screening data: %s", json.dumps(payload))
        self.session.update_agent(MainAgent(payload=payload))


class MainAgent(Agent):
    def __init__(self, payload: dict):
        super().__init__(
            instructions="""
            You are the interview agent.
            Read the collected candidate data before acting.
            Decide what to do based on whether the candidate is interested.
            If the candidate is interested, ask exactly one question: "What is Artificial Intelligence?"
            Wait for the user's reply before saying anything else.
            After the reply, thank them and end the conversation politely.
            If the candidate is not interested, say "All the best" and end politely.
            Do not mention internal routing or payload details.
            """
        )
        self.payload = payload
        self._done = False

    async def on_enter(self):
        name = self.payload["candidate"]["name"]
        interested = self.payload["candidate"]["interested"]
        print_results_to_terminal(self.payload)
        logger.info("Main agent received payload: %s", json.dumps(self.payload))
        if not interested:
            await say_or_print(self.session, f"Thanks, {name}. All the best, and thank you for your time.")
            self.session.shutdown(drain=True)
            return

        await say_or_print(self.session, f"Thanks, {name}. Let's begin the interview.")
        await say_or_print(self.session, "What is Artificial Intelligence?")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if self._done:
            return
        self._done = True
        await say_or_print(self.session, "Thank you. That's all I needed for now.")
        self.session.shutdown(drain=True)


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="interview-salary-branch")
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
