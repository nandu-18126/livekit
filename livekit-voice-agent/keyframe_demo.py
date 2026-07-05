import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.error import HTTPError, URLError

from dotenv import load_dotenv

load_dotenv(override=True)

ROOT = Path(__file__).resolve().parent
INDEX_HTML = ROOT / "index.html"
KEYFRAME_API_KEY = os.getenv("KEYFRAME_API_KEY")
DEFAULT_PERSONA_ID = os.getenv("KEYFRAME_PERSONA_ID", "").strip()
VOICE_AGENT_DETAILS_JSON = os.getenv("KEYFRAME_VOICE_AGENT_DETAILS_JSON", "{}")


def build_session_payload(*, persona_id: str = "") -> dict:
    if not KEYFRAME_API_KEY:
        raise RuntimeError("KEYFRAME_API_KEY is not set in .env")
    if not persona_id:
        raise RuntimeError("Set KEYFRAME_PERSONA_ID in .env")

    import urllib.request

    body: dict[str, str] = {}
    body["persona_id"] = persona_id

    req = urllib.request.Request(
        "https://api.keyframelabs.com/v1/sessions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {KEYFRAME_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        cause = (
            "keyframe_api_key_or_persona_not_authorized"
            if exc.code in (401, 403)
            else "keyframe_api_error"
        )
        raise RuntimeError(
            json.dumps(
                {
                    "source": "keyframe",
                    "httpStatus": exc.code,
                    "cause": cause,
                    "message": body or exc.reason,
                    "personaId": persona_id,
                }
            )
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            json.dumps(
                {
                    "source": "keyframe",
                    "cause": "network_error",
                    "message": str(exc.reason),
                    "personaId": persona_id,
                }
            )
        ) from exc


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
        if parsed.path == "/api/session":
            query = parse_qs(parsed.query)
            requested_persona_id = query.get("persona_id", [DEFAULT_PERSONA_ID])[0].strip() or DEFAULT_PERSONA_ID
            try:
                session = build_session_payload(
                    persona_id=requested_persona_id,
                )

                try:
                    voice_agent_details = json.loads(VOICE_AGENT_DETAILS_JSON)
                except json.JSONDecodeError:
                    voice_agent_details = {}
                payload = {
                    "sessionDetails": session,
                    "voiceAgentDetails": voice_agent_details,
                    "personaId": requested_persona_id,
                }
                self._send(json.dumps(payload).encode("utf-8"), "application/json")
            except Exception as exc:
                error_text = str(exc)
                try:
                    error_payload = json.loads(error_text)
                except json.JSONDecodeError:
                    error_payload = {
                        "source": "local",
                        "cause": "unknown_error",
                        "message": error_text,
                        "personaId": requested_persona_id,
                    }
                self._send(
                    json.dumps({"error": error_payload}).encode("utf-8"),
                    "application/json",
                    status=500,
                )
                print(f"Session error: {json.dumps(error_payload)}", file=sys.stderr, flush=True)
            return

        html = INDEX_HTML.read_text(encoding="utf-8").replace(
            "{{DEFAULT_PERSONA}}",
            DEFAULT_PERSONA_ID or "Keyframe Persona",
        )
        self._send(html.encode("utf-8"), "text/html; charset=utf-8")

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    server = HTTPServer(("127.0.0.1", port), DemoHandler)
    print(f"Keyframe demo running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
