# LiveKit Voice Agent

This project contains a collection of LiveKit voice-agent experiments and supporting UIs for:

- voice-only agent flows
- browser and avatar demos
- interview, hiring, salary, and task workflows
- LiveKit session and token helpers

The main voice agent entrypoint is [`voice_agent.py`](voice_agent.py), which starts a LiveKit agent session using:

- Deepgram for STT
- Groq-hosted Llama for LLM responses
- Cartesia for TTS
- Silero VAD and English turn detection

The UI helper is [`livekit_agent_ui.py`](livekit_agent_ui.py), which serves the HTML UI and creates LiveKit session tokens.

## Requirements

- Python 3.11 or newer
- LiveKit agent dependencies from `pyproject.toml`
- Environment variables in `.env`

## Environment

Create a `.env` file with the LiveKit and model credentials required by the scripts. Common values used by the project include:

- `LIVEKIT_URL`
- `LIVEKIT_API_KEY`
- `LIVEKIT_API_SECRET`
- `GROQ_API_KEY`
- `ROOM_NAME`
- `LIVEKIT_AGENT_NAME`

The repo ignores `.env` files so secrets do not get committed.

## Install

```bash
pip install uv
uv sync
```

## Run the voice agent

```bash
uv run python voice_agent.py
```

## Run the UI helper

```bash
uv run python livekit_agent_ui.py
```

Then open the local UI endpoint printed in the terminal.

## Project Files

Some notable files in this folder:

- `agent.py`, `final.py`, `fallback*.py`, `task*.py`, `interview*.py`
- `avatar.py`, `browser_avatar_demo.py`, `heygen*.py`, `keyframe*.py`, `bithuman*.py`
- `data.py`, `decision.py`, `model.py`, `salary.py`, `user.py`, `voice.py`
- `llm_test.py`, `sarvam_sdk_test.py`, `x_deepgram.py`

Many of these are alternate agent flows, demos, or quick experiments.
