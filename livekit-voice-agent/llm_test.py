import asyncio
import sys

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import llm

from user import DEFAULT_LLM_MODEL, DEFAULT_SARVAM_API_KEY, SYSTEM_INSTRUCTIONS, SarvamLLM, _normalize_llm_reply


async def main() -> None:
    load_dotenv()

    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        prompt = input("Enter prompt: ").strip()

    if not prompt:
        raise SystemExit("No prompt provided.")

    if not DEFAULT_SARVAM_API_KEY:
        raise SystemExit("SARVAM_API_KEY is not set.")

    model = SarvamLLM(model=DEFAULT_LLM_MODEL, api_key=DEFAULT_SARVAM_API_KEY)
    try:
        chat_ctx = llm.ChatContext.empty()
        chat_ctx.add_message(role="system", content=SYSTEM_INSTRUCTIONS)
        chat_ctx.add_message(role="user", content=prompt)

        stream = model.chat(
            chat_ctx=chat_ctx,
            tools=[],
            conn_options=agents.DEFAULT_API_CONNECT_OPTIONS,
        )
        collected = await stream.collect()
        raw_text = collected.text or ""
        clean_text = _normalize_llm_reply(raw_text)

        print("\n--- RAW ---")
        print(raw_text)
        print("\n--- CLEAN ---")
        print(clean_text)

        if collected.tool_calls:
            print("\n--- TOOL CALLS ---")
            for tool_call in collected.tool_calls:
                print(tool_call)
    finally:
        await model.aclose()


if __name__ == "__main__":
    asyncio.run(main())
