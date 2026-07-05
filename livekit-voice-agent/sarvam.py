import os
import re

from dotenv import load_dotenv
from sarvamai import SarvamAI


META_LINE_MARKERS = (
    "deconstruct the user's request",
    "brainstorming",
    "structuring the answer",
    "drafting the content",
    "analyze the user's input",
    "identify the core components",
    "recall previous interactions",
    "formulate a response",
    "thinking",
    "reasoning",
    "reply in",
    "answer in",
    "current reply language",
    "first answer",
    "ensure the final answer",
    "if the user speaks",
    "you are a helpful voice ai assistant",
    "never transliterate",
    "do not add parenthetical translations",
)

LEADING_RECAP_RE = re.compile(
    r"(?i)^\s*(?:"
    r"reiterate the central idea|"
    r"the central idea is|"
    r"the key idea is|"
    r"in short|"
    r"simply put|"
    r"to put it simply|"
    r"to summarize|"
    r"summary"
    r")\s*:?\s*"
)

LEADING_LABEL_RE = re.compile(
    r"(?i)^\s*(?:\*{1,2}\s*)?"
    r"(conclusion|final answer|answer|result|economic|economy|agriculture|water resources|society|challenges)"
    r"\s*(?:\*{1,2}\s*)?:?\s*"
)


def _strip_markdown(text: str) -> str:
    text = re.sub(r"(?is)<think>.*?</think>", "", text)
    text = re.sub(r"(?is)</think>", "", text)
    text = re.sub(r"(?is)<think>", "", text)
    text = re.sub(r"(?m)^\s*[\*\-\•]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+\.\s+", "", text)
    text = re.sub(r"(?m)^\s*#+\s+", "", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^\s*[\s\"“”'`]+", "", text)
    text = re.sub(r"[\s\"“”'`]+$", "", text)
    text = LEADING_LABEL_RE.sub("", text)
    text = re.sub(r"^\s*[\s:,-]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_reasoning_line(line: str) -> bool:
    lowered = line.lower().strip()
    if not lowered:
        return True
    if lowered.startswith(("1.", "2.", "3.", "4.", "5.")):
        return True
    return any(marker in lowered for marker in META_LINE_MARKERS)


def _is_good_candidate(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower().strip()
    if lowered in {"yes", "no", "maybe"}:
        return True
    if len(text.split()) < 4:
        return False
    if text.endswith((":", "-", "—", '"', "'")):
        return False
    if text.startswith(("**", "*", "-", "•")):
        return False
    if re.match(r"(?i)^[a-z][^:]{0,40}\s*:\s*$", text):
        return False
    if lowered.startswith(("its primary", "its main", "the main", "one of the", "another key")):
        return False
    if lowered.startswith(("reiterate the central idea", "the central idea is", "the key idea is")):
        return False
    if lowered.startswith(("reply in", "answer in", "current reply language", "first answer", "if the user speaks")):
        return False
    if any(marker in lowered for marker in META_LINE_MARKERS):
        return False
    return True


def _normalize_answer(text: str) -> str:
    text = _strip_markdown(text)
    text = LEADING_RECAP_RE.sub("", text)
    text = re.sub(r"(?i)^\s*(conclusion|final answer|answer|result)\s*:?\s*", "", text)
    text = re.sub(r"\s*:\s*", ": ", text, count=1) if ":" in text else text
    text = re.sub(r"[,\s]+$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _final_answer_from_reasoning(reasoning: str) -> str:
    cleaned_reasoning = _strip_markdown(reasoning)
    if not cleaned_reasoning:
        return ""

    # Prefer a complete sentence near the end of the reasoning block.
    sentence_candidates = re.split(r"(?<=[.!?])\s+|\n+", cleaned_reasoning)
    for candidate in reversed(sentence_candidates):
        candidate = _normalize_answer(candidate)
        if _is_good_candidate(candidate):
            return candidate

    # Fall back to the last non-meta line if no full sentence was found.
    lines = [line.strip() for line in reasoning.splitlines() if line.strip()]
    for line in reversed(lines):
        if _is_reasoning_line(line):
            continue
        candidate = _normalize_answer(line)
        if _is_good_candidate(candidate):
            return candidate

    return _normalize_answer(reasoning)


def main() -> None:
    load_dotenv()

    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise SystemExit("SARVAM_API_KEY is not set.")

    prompt = " ".join(os.sys.argv[1:]).strip()
    if not prompt:
        prompt = "Explain the significance of the Indian monsoon season."

    client = SarvamAI(api_subscription_key=api_key)
    response = client.chat.completions(
        model=os.getenv("LLM_MODEL", "sarvam-30b"),
        messages=[
            {
                "role": "system",
                "content": "You are an AI assistant. Return only the final answer. Do not include reasoning or analysis.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.5")),
        top_p=1,
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1000")),
    )

    message = response.choices[0].message
    content = getattr(message, "content", None)
    output_text = getattr(message, "output_text", None)
    reasoning_content = getattr(message, "reasoning_content", None)

    final_text = content or output_text
    if not final_text and isinstance(reasoning_content, str) and reasoning_content.strip():
        final_text = _final_answer_from_reasoning(reasoning_content)

    if final_text:
        print(_normalize_answer(final_text))
        return

    raise SystemExit("No answer text received from model.")


if __name__ == "__main__":
    main()
