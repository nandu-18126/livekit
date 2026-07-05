import os
import sys

from dotenv import load_dotenv

try:
    from sarvamai import SarvamAI
except ImportError as exc:
    raise SystemExit(
        "sarvamai is not installed. Install it, then rerun this test."
    ) from exc


def main() -> None:
    load_dotenv()

    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        prompt = input("Enter prompt: ").strip()

    if not prompt:
        raise SystemExit("No prompt provided.")

    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise SystemExit("SARVAM_API_KEY is not set.")

    client = SarvamAI(
        api_subscription_key=api_key,
    )
    response = client.chat.completions(
        model=os.getenv("LLM_MODEL", "sarvam-30b"),
        messages=[
            {"role": "system", "content": "You are a helpful voice assistant. Reply briefly and directly."},
            {"role": "user", "content": prompt},
        ],
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        top_p=1,
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "200")),
    )

    message = response.choices[0].message
    print("\n--- MESSAGE FIELDS ---")
    if hasattr(message, "model_dump"):
        print(message.model_dump())
    else:
        print(message)

    content = getattr(message, "content", None)
    reasoning_content = getattr(message, "reasoning_content", None)
    output_text = getattr(message, "output_text", None)

    print("\n--- CONTENT ---")
    print(content)
    print("\n--- REASONING ---")
    print(reasoning_content)
    print("\n--- OUTPUT TEXT ---")
    print(output_text)

    final_text = content or output_text or reasoning_content
    print("\n--- FINAL TEXT ---")
    print(final_text)


if __name__ == "__main__":
    main()
