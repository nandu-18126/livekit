import json
import os

import sys

from dotenv import load_dotenv
from livekit.agents import Agent, AgentServer, AgentSession, cli
from livekit.plugins import cartesia, deepgram, silero
from livekit.plugins.openai import LLM


if sys.platform == "win32":
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()


DEFAULT_LLM_MODEL = "llama-3.1-8b-instant"
GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_LLM_MAX_COMPLETION_TOKENS = "80"
DISABLE_TTS = os.getenv("DISABLE_TTS", "0").lower() in {"1", "true", "yes"}
RESULTS_PATH = "normal_collected_data.json"


def extract_json_message(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`").strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        stripped = stripped[start : end + 1]

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return text.strip()

    message = parsed.get("message")
    return str(message).strip() if message else ""


def print_llm_data_output(text: str) -> bool:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`").strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()

    if not stripped.startswith("{"):
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return False
        stripped = stripped[start : end + 1]

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        print("\n===== Invalid Final JSON From Prompt-Only Agent =====")
        print(text.strip())
        print("====================================================\n", flush=True)
        return False

    print("\n===== JSON From Prompt-Only Agent =====")
    print(json.dumps(parsed, indent=2))
    print("=======================================\n", flush=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2)
    return True


INTERVIEW_INSTRUCTIONS = """
You are a strict data collection assistant.

Your task is to collect the following fields from the user:
- name
- email
- phone_number
- recording_consent
- interested
- location
- work_experience
- current_role
- notice_period
- expected_salary
- night_shift_ok
- preferred_work_mode

Rules:
- Ask one short question at a time.
- Collect only the field currently missing.
- Store whatever the user says as the value for the current field.
- Do not validate, correct, reject, or re-ask because of format.
- Do not normalize spoken email, phone, yes/no, salary, or any other answer.
- Preserve the user's wording as closely as possible.
- Move to the next field after each user answer.
- If the user says they are not interested, store that answer in interested and stop asking the job-detail questions.
- Do not invent values for fields the user has not answered.
- Every assistant response must be exactly one valid JSON object and no extra words.
- Never answer in plain text outside JSON.
- Put the next spoken question or acknowledgement in the "message" field.
- Keep "message" short and natural.
- Set "complete" to false while collecting data.
- Set "complete" to true only when the interview is finished.
- Use null only for fields not answered yet.
- Use this exact JSON shape on every response:
{
  "message": "What is your name?",
  "next_field": "name",
  "complete": false,
  "candidate": {
    "name": null,
    "email": null,
    "phone_number": null,
    "recording_consent": null,
    "interested": null,
    "location": null,
    "work_experience": null,
    "current_role": null,
    "notice_period": null,
    "expected_salary": null,
    "night_shift_ok": null,
    "preferred_work_mode": null
  }
}
- Replace null for the current field with the user's latest answer, exactly as spoken.
"""


class InterviewPromptAgent(Agent):
    def __init__(self):
        super().__init__(instructions=INTERVIEW_INSTRUCTIONS)

    async def on_enter(self):
        await self.session.generate_reply(
            instructions='Return JSON only. Set message to "What is your name?", next_field to "name", complete to false, and all candidate fields to null.'
        )

    async def tts_node(self, text, model_settings):
        async def message_text():
            buffer = ""
            async for chunk in text:
                buffer += chunk

            message = extract_json_message(buffer)
            if message:
                yield message

        async for frame in Agent.default.tts_node(self, message_text(), model_settings):
            yield frame


server = AgentServer()


def prewarm(proc):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="prompt-interview-agent")
async def entrypoint(ctx):
    tts = None
    if not DISABLE_TTS:
        tts = cartesia.TTS(
            api_key=os.getenv("CARTESIA_API_KEY"),
            model=os.getenv("CARTESIA_TTS_MODEL", "sonic-2"),
            voice=os.getenv("CARTESIA_VOICE", "e8e5fffb-252c-436d-b842-8879b84445b6"),
            word_timestamps=False,
        )

    session = AgentSession(
        stt=deepgram.STT(
            model=os.getenv("DEEPGRAM_MODEL", "nova-3"),
            language=os.getenv("DEEPGRAM_LANGUAGE", "en-US"),
            interim_results=True,
            punctuate=True,
            api_key=os.getenv("DEEPGRAM_API_KEY"),
        ),
        llm=LLM(
            model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
            api_key=os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", GROQ_OPENAI_BASE_URL),
            max_completion_tokens=int(
                os.getenv("LLM_MAX_COMPLETION_TOKENS", "400")
            ),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
            extra_body={"response_format": {"type": "json_object"}},
        ),
        tts=tts,
        vad=ctx.proc.userdata["vad"],
        max_tool_steps=2,
        preemptive_generation=False,
    )

    if DISABLE_TTS:
        session.output.set_audio_enabled(False)

    @session.on("conversation_item_added")
    def _on_conversation_item_added(ev):
        item = ev.item
        role = getattr(item, "role", None)
        text = getattr(item, "text_content", None)
        if not text:
            return

        if role == "assistant":
            print_llm_data_output(text)

    await session.start(
        agent=InterviewPromptAgent(),
        room=ctx.room,
    )


if __name__ == "__main__":
    cli.run_app(server)
