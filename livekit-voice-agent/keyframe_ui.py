import json
import os
import sys
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from livekit.api import AccessToken, RoomAgentDispatch, RoomConfiguration, VideoGrants


load_dotenv(override=True)

ROOT = Path(__file__).resolve().parent
INDEX_HTML = ROOT / "keyframe_ui.html"

LIVEKIT_URL = os.getenv("LIVEKIT_URL", "").strip()
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "").strip()
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "").strip()
ROOM_NAME = os.getenv("KEYFRAME_ROOM_NAME", os.getenv("LIVEKIT_ROOM_NAME", "keyframe-avatar-room")).strip()
AGENT_NAME = os.getenv("KEYFRAME_LIVEKIT_AGENT_NAME", "lyra-voice-agent").strip()
AVATAR_IDENTITY = os.getenv("KEYFRAME_AVATAR_IDENTITY", "keyframe-avatar-agent").strip()
PERSONA_ID = os.getenv("KEYFRAME_PERSONA_ID", "").strip()
PERSONA_SLUG = os.getenv("KEYFRAME_PERSONA_SLUG", "public:cosmo_persona-1.5-live").strip()


def build_livekit_session(room_name: str) -> dict:
    if not LIVEKIT_URL or not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
        raise RuntimeError("Set LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET in .env")

    participant_identity = f"keyframe-ui-{uuid.uuid4().hex[:8]}"
    metadata = {
        "source": "keyframe_ui",
        "agent_file": "avatar.py",
        "avatar": "keyframe",
        "avatar_identity": AVATAR_IDENTITY,
        "persona_id": PERSONA_ID,
        "persona_slug": PERSONA_SLUG,
        "stt": "deepgram/nova-3",
        "llm": "groq/llama-3.1-8b-instant",
        "tts": "cartesia/sonic-3",
    }

    token = (
        AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(participant_identity)
        .with_name("Keyframe UI User")
        .with_grants(
            VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .with_room_config(
            RoomConfiguration(
                agents=[
                    RoomAgentDispatch(
                        agent_name=AGENT_NAME,
                        metadata=json.dumps(metadata),
                    )
                ]
            )
        )
        .to_jwt()
    )

    return {
        "wsUrl": LIVEKIT_URL,
        "token": token,
        "roomName": room_name,
        "participantIdentity": participant_identity,
        "agentName": AGENT_NAME,
        "avatarIdentity": AVATAR_IDENTITY,
        "models": metadata,
    }


class KeyframeUiHandler(BaseHTTPRequestHandler):
    def _send(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path == "/api/session":
            query = parse_qs(parsed.query)
            room_name = query.get("room", [ROOM_NAME])[0].strip() or ROOM_NAME
            try:
                payload = build_livekit_session(room_name)
                self._send(json.dumps(payload).encode("utf-8"), "application/json")
            except Exception as exc:
                error_payload = {
                    "source": "keyframe_ui",
                    "cause": "session_error",
                    "message": str(exc),
                    "roomName": room_name,
                }
                self._send(
                    json.dumps({"error": error_payload}).encode("utf-8"),
                    "application/json",
                    status=500,
                )
                print(f"Session error: {json.dumps(error_payload)}", file=sys.stderr, flush=True)
            return

        if parsed.path not in {"/", "/index.html"}:
            self._send(b"Not found", "text/plain; charset=utf-8", status=404)
            return

        html = INDEX_HTML.read_text(encoding="utf-8")
        html = html.replace("{{ROOM_NAME}}", ROOM_NAME)
        html = html.replace("{{AGENT_NAME}}", AGENT_NAME)
        html = html.replace("{{AVATAR_IDENTITY}}", AVATAR_IDENTITY)
        html = html.replace("{{LIVEKIT_URL}}", LIVEKIT_URL)
        html = html.replace("{{PERSONA}}", PERSONA_ID or PERSONA_SLUG)
        self._send(html.encode("utf-8"), "text/html; charset=utf-8")

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    port = int(os.getenv("KEYFRAME_UI_PORT", os.getenv("PORT", "8005")))
    server = HTTPServer(("127.0.0.1", port), KeyframeUiHandler)
    print(f"Keyframe avatar UI running at http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
