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
INDEX_HTML = ROOT / "browser_avatar.html"

LIVEKIT_URL = os.getenv("LIVEKIT_URL", "").strip()
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "").strip()
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "").strip()
ROOM_NAME = os.getenv("LIVEKIT_ROOM_NAME", os.getenv("ROOM_NAME", "visual-avatar")).strip()
AGENT_NAME = os.getenv("LIVEKIT_AGENT_NAME", "lyra-voice-agent").strip()
AVATAR_IDENTITY = os.getenv("LIVEKIT_AVATAR_IDENTITY", "keyframe-avatar-agent").strip()


def build_livekit_session(room_name: str) -> dict:
    if not LIVEKIT_URL or not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
        raise RuntimeError("Set LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET in .env")

    participant_identity = f"browser-{uuid.uuid4().hex[:8]}"

    token = (
        AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(participant_identity)
        .with_name("Browser User")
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
                        metadata=json.dumps({"source": "browser_avatar_demo"}),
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
    }


class DemoHandler(BaseHTTPRequestHandler):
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
        if parsed.path == "/api/livekit-session":
            query = parse_qs(parsed.query)
            room_name = query.get("room_name", [ROOM_NAME])[0].strip() or ROOM_NAME
            try:
                payload = build_livekit_session(room_name)
                self._send(json.dumps(payload).encode("utf-8"), "application/json")
            except Exception as exc:
                error_payload = {
                    "source": "livekit",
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

        html = INDEX_HTML.read_text(encoding="utf-8")
        html = html.replace("{{ROOM_NAME}}", ROOM_NAME)
        html = html.replace("{{AGENT_NAME}}", AGENT_NAME)
        html = html.replace("{{AVATAR_IDENTITY}}", AVATAR_IDENTITY)
        html = html.replace("{{LIVEKIT_URL}}", LIVEKIT_URL)
        self._send(html.encode("utf-8"), "text/html; charset=utf-8")

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    port = int(os.getenv("PORT", "8001"))
    server = HTTPServer(("127.0.0.1", port), DemoHandler)
    print(f"Browser avatar demo running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
