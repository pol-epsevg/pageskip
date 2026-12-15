import re

EMAIL_HEADER_RE = re.compile(
    r"^(De|A|Cc|Cco|Per a|Enviat|Data|Assumpte|From|To|Sent|Subject|Date)\s*:.*$",
    re.IGNORECASE,
)
PIPE_GARBAGE_RE = re.compile(r"^[\s|:-]+$")
IGNORED_LINES = {"per a mi", "para mí", "cos del missatge:"}


def clean_ticket_text(text: str) -> str:
    if not text:
        return ""

    text = re.split(
        r"Notificació de creació de tiquet",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if EMAIL_HEADER_RE.match(stripped):
            continue
        if PIPE_GARBAGE_RE.match(stripped):
            continue
        if stripped.lower() in IGNORED_LINES:
            continue
        cleaned_lines.append(stripped)

    return "\n".join(cleaned_lines)
