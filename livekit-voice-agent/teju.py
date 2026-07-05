from dotenv import load_dotenv

import os
import re
import time
import uuid

from openai import AsyncOpenAI

from livekit import agents, rtc
from livekit.agents import (
    APIConnectOptions,
    AgentServer,
    AgentSession,
    Agent,
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    NotGivenOr,
    llm,
    room_io,
)
from livekit.plugins import sarvam, noise_cancellation
from opentelemetry import metrics

load_dotenv(".env.local", override=True)

NEMOTRON_BASE_URL = os.getenv(
    "NEMOTRON_BASE_URL",
    "https://flagstick-carnivore-krypton.ngrok-free.dev/v1",
)
NEMOTRON_MODEL = "nemotron"
NEMOTRON_MAX_TOKENS = 48
_TOKENISH_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _normalize_base_url(base_url: str) -> str:
    base_url = base_url.strip().strip("\"'")
    if not base_url.startswith(("http://", "https://")):
        base_url = f"https://{base_url}"
    if not base_url.endswith("/v1"):
        base_url = f"{base_url.rstrip('/')}/v1"
    return base_url


def _estimate_token_count(text: str) -> int:
    # Client-side fallback for Colab endpoints that still return dummy usage.
    return max(1, len(_TOKENISH_RE.findall(text)))


def _has_dummy_usage(prompt_tokens: int, completion_tokens: int, total_tokens: int) -> bool:
    return prompt_tokens == 1 and completion_tokens == 1 and total_tokens == 2


class NemotronEndpointLLM(llm.LLM):
    def __init__(self) -> None:
        super().__init__()
        self._base_url = _normalize_base_url(NEMOTRON_BASE_URL)
        self._client = AsyncOpenAI(
            api_key="dummy",
            base_url=self._base_url,
            timeout=60.0,
            max_retries=0,
        )

    @property
    def model(self) -> str:
        return NEMOTRON_MODEL

    @property
    def provider(self) -> str:
        return "ngrok-colab-nemotron"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict] = NOT_GIVEN,
    ) -> llm.LLMStream:
        return NemotronEndpointStream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
        )

    async def aclose(self) -> None:
        await self._client.close()

    def messages_from_chat_ctx(self, chat_ctx: llm.ChatContext) -> list[dict[str, str]]:
        messages = []

        for message in chat_ctx.messages():
            content = (message.text_content or "").strip()
            if not content:
                continue

            role = "system" if message.role == "developer" else message.role
            messages.append({"role": role, "content": content})

        if not messages:
            messages.append({"role": "user", "content": "Hello"})

        return messages


class NemotronEndpointStream(llm.LLMStream):

    async def _run(self) -> None:

        request_id = f"nemotron-{uuid.uuid4().hex}"
        messages = self._llm.messages_from_chat_ctx(self._chat_ctx)
        started_at = time.perf_counter()
        first_token_at: float | None = None
        content_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        usage_source = "server"
        stream_chunks = 0
        content_chunks = 0

        stream = await self._llm._client.chat.completions.create(
            model=NEMOTRON_MODEL,
            messages=messages,
            max_tokens=NEMOTRON_MAX_TOKENS,
            temperature=0.5,
            stream=True,
            stream_options={"include_usage": True},
        )

        async with stream:
            async for chunk in stream:
                stream_chunks += 1
                if chunk.usage is not None:
                    prompt_tokens = int(chunk.usage.prompt_tokens or 0)
                    completion_tokens = int(chunk.usage.completion_tokens or 0)
                    total_tokens = int(chunk.usage.total_tokens or 0)
                    continue

                for choice in chunk.choices:
                    delta = choice.delta
                    delta_content = delta.content if delta else None
                    if not delta_content:
                        continue

                    if first_token_at is None:
                        first_token_at = time.perf_counter()

                    content_parts.append(delta_content)
                    content_chunks += 1
                    self._event_ch.send_nowait(
                        llm.ChatChunk(
                            id=request_id,
                            delta=llm.ChoiceDelta(
                                role="assistant",
                                content=delta_content,
                            ),
                        )
                    )

        latency = time.perf_counter() - started_at
        content = "".join(content_parts)

        if not content.strip():
            fallback_started_at = time.perf_counter()
            response = await self._llm._client.chat.completions.create(
                model=NEMOTRON_MODEL,
                messages=messages,
                max_tokens=NEMOTRON_MAX_TOKENS,
                temperature=0.5,
                stream=False,
            )
            latency = time.perf_counter() - fallback_started_at
            content = (response.choices[0].message.content or "").strip()
            usage = response.usage
            prompt_tokens = (
                int(usage.prompt_tokens)
                if usage and usage.prompt_tokens is not None
                else 0
            )
            completion_tokens = (
                int(usage.completion_tokens)
                if usage and usage.completion_tokens is not None
                else 0
            )
            total_tokens = (
                int(usage.total_tokens)
                if usage and usage.total_tokens is not None
                else prompt_tokens + completion_tokens
            )
            usage_source = "server_non_streaming_fallback"

            if content:
                first_token_at = fallback_started_at + latency
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=request_id,
                        delta=llm.ChoiceDelta(
                            role="assistant",
                            content=content,
                        ),
                    )
                )

        if _has_dummy_usage(prompt_tokens, completion_tokens, total_tokens):
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0

        if not total_tokens:
            prompt_tokens = sum(
                _estimate_token_count(message["content"]) + 4
                for message in messages
            )
            completion_tokens = _estimate_token_count(content)
            total_tokens = prompt_tokens + completion_tokens
            usage_source = f"client_estimate_after_{usage_source}"

        tokens_per_second = (
            completion_tokens / latency
            if latency > 0 and completion_tokens > 0
            else 0.0
        )
        ttft_ms = (
            (first_token_at - started_at) * 1000
            if first_token_at is not None
            else 0.0
        )

        print("\n===== NEMOTRON LLM METRICS =====")
        print(f"request_id: {request_id}")
        print(f"base_url: {self._llm._base_url}")
        print(f"stream_chunks: {stream_chunks}")
        print(f"content_chunks: {content_chunks}")
        print(f"llm_ttft_ms: {ttft_ms:.0f}")
        print(f"llm_latency_ms: {latency * 1000:.0f}")
        print(f"prompt_tokens: {prompt_tokens}")
        print(f"completion_tokens: {completion_tokens}")
        print(f"total_tokens: {total_tokens}")
        print(f"usage_source: {usage_source}")
        print(f"completion_tokens_per_second: {tokens_per_second:.2f}")
        print("================================\n")

        self._event_ch.send_nowait(
            llm.ChatChunk(
                id=request_id,
                usage=llm.CompletionUsage(
                    completion_tokens=completion_tokens,
                    prompt_tokens=prompt_tokens,
                    total_tokens=total_tokens,
                ),
            )
        )

class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""
You are a helpful voice assistant. Keep answers concise: one or two short
sentences unless the user asks for detail.
""",
        )

server = AgentServer()

@server.rtc_session()
async def my_agent(ctx: agents.JobContext):

    session = AgentSession(

        # Nemotron running on Colab/ngrok via non-streaming OpenAI-compatible API.
        llm=NemotronEndpointLLM(),

        stt=sarvam.STT(
            language="en-IN"
        ),

        tts=sarvam.TTS(
            target_language_code="en-IN",
            speaker="karun"
        ),

        turn_handling={
            "endpointing": {
                "min_delay": 1.0,
                "max_delay": 4.0,
            },
            "interruption": {
                "min_words": 3,
            },
        },
    )

    last_final_transcript_at: float | None = None
    last_final_transcript: str | None = None

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(event) -> None:
        nonlocal last_final_transcript_at, last_final_transcript

        if not event.is_final or not event.transcript.strip():
            return

        last_final_transcript_at = time.perf_counter()
        last_final_transcript = event.transcript

        print("\n===== LIVEKIT USER TURN =====")
        print(f"final_transcript: {event.transcript}")
        print(f"language: {event.language}")
        print("=============================\n")

    @session.on("agent_state_changed")
    def _on_agent_state_changed(event) -> None:
        nonlocal last_final_transcript_at, last_final_transcript

        if event.new_state != "speaking" or last_final_transcript_at is None:
            return

        e2e_latency = time.perf_counter() - last_final_transcript_at

        print("\n===== LIVEKIT E2E LATENCY =====")
        print(f"from_final_transcript_to_agent_speaking_ms: {e2e_latency * 1000:.0f}")
        print(f"transcript: {last_final_transcript}")
        print("includes: LLM request + TTS first audio/playout startup")
        print("excludes: user speech duration before final transcript")
        print("===============================\n")

        last_final_transcript_at = None
        last_final_transcript = None

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params:
                    noise_cancellation.BVCTelephony()
                    if params.participant.kind ==
                    rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                    else noise_cancellation.BVC(),
            ),
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)