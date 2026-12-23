from dataclasses import dataclass, field
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
import re


@dataclass
class EmailImage:
    filename: str | None
    content_type: str
    content_id: str | None
    inline: bool
    data: bytes = field(repr=False)

@dataclass
class ParsedEmail:
    subject: str
    sender: str
    headers: list[tuple[str, str]]
    plain_text: str
    html: str
    body_text: str
    images: list[EmailImage]

class HtmlTextParser(HTMLParser):
    BLOCK_TAGS = {
        "br", "p", "div", "li", "tr", "blockquote",
        "h1", "h2", "h3", "h4", "h5", "h6",
    }
    HIDDEN_TAGS = {"head", "script", "style", "template"}

    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []
        self.hidden_tags: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        if tag in self.HIDDEN_TAGS:
            self.hidden_tags.append(tag)
        elif not self.hidden_tags:
            if tag in self.BLOCK_TAGS:
                self.chunks.append("\n")
            elif tag in {"td", "th"}:
                self.chunks.append(" ")

    def handle_endtag(self, tag) -> None:
        if self.hidden_tags:
            if self.hidden_tags[-1] == tag:
                self.hidden_tags.pop()
        elif tag in self.BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden_tags:
            self.chunks.append(re.sub(r"\s+", " ", data))

def decode_text(part: EmailMessage | None) -> str:
    if part is None:
        return ""

    data = part.get_payload(decode=True) or b""
    for encoding in (part.get_content_charset(), "utf-8-sig", "cp1251"):
        if encoding is None:
            continue
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue

    return data.decode("utf-8", errors="replace")

def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b\u2060\ufeff\x00]", "", text)
    lines = [line.strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

def extract_images(message: EmailMessage) -> list[EmailImage]:
    images = []

    for part in message.walk():
        if part.get_content_maintype() != "image" or part.is_multipart():
            continue

        content_id = str(part.get("Content-ID", "")).strip().strip("<>") or None
        disposition = part.get_content_disposition()

        images.append(
            EmailImage(
                filename=part.get_filename(),
                content_type=part.get_content_type(),
                content_id=content_id,
                inline=disposition == "inline"
                or (disposition is None and content_id is not None),
                data=part.get_payload(decode=True) or b"",
            )
        )

    return images

def parse_eml(path: Path) -> ParsedEmail:
    with path.open("rb") as source:
        message = BytesParser(policy=policy.default).parse(source)

    if not message.keys():
        raise ValueError("В письме не найдены заголовки EML")

    plain_text = decode_text(message.get_body(preferencelist=("plain",)))
    html = decode_text(message.get_body(preferencelist=("html",)))

    body_text = clean_text(plain_text)
    if not body_text and html:
        parser = HtmlTextParser()
        parser.feed(html)
        parser.close()
        body_text = clean_text("".join(parser.chunks))

    return ParsedEmail(
        subject=str(message.get("Subject", "")),
        sender=str(message.get("From", "")),
        headers=[(name, str(value)) for name, value in message.items()],
        plain_text=plain_text,
        html=html,
        body_text=body_text,
        images=extract_images(message),
    )


@dataclass(frozen=True)
class Span:
    source: str
    kind: str
    start: int
    end: int
    text: str

@dataclass(frozen=True)
class EmailSegments:
    zones: list[Span]
    sentences: list[Span]

GREETING = re.compile(
    r"^(?:здравствуйте|доброе утро|добрый день|добрый вечер|привет|"
    r"уважаем(?:ый|ая|ые)|hello|hi|dear|good morning|good afternoon)\b",
    re.IGNORECASE,
)

SIGNATURE = re.compile(
    r"^(?:--\s*$|с уважением\b|best regards\b|kind regards\b|"
    r"regards\b|sincerely\b)",
    re.IGNORECASE,
)

QUOTED_HEADER = re.compile(
    r"^(?:On .+ wrote:|.+ написал(?:а|[(]а[)])?:|"
    r"-+\s*(?:Original Message|Forwarded message|Исходное сообщение)\s*-+)$",
    re.IGNORECASE,
)

SENTENCE_END = re.compile(r"""[.!?…]+[»”"')\]]*(?=\s|$)""")

ABBREVIATION = re.compile(
    r"(?:\b(?:г|ул|стр|рис|см|им|mr|mrs|ms|dr|prof)\."
    r"|\b(?:т\.\s*[деип]|т\.|e\.g|i\.e)\."
    r"|\b[А-ЯЁA-Z]\.)$",
    re.IGNORECASE,
)

def make_span(
    source: str, kind: str, text: str, start: int, end: int
) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1

    if start == end:
        return None

    return Span(source, kind, start, end, text[start:end])

def split_body_zones(body: str) -> list[Span]:
    zones = []
    offset = 0
    zone_start = 0
    current_kind = None
    first_nonempty = True
    in_signature = False
    in_quoted_history = False

    for line in body.splitlines(keepends=True):
        line_start = offset
        offset += len(line)
        stripped = line.strip()
        if not stripped:
            continue

        if QUOTED_HEADER.fullmatch(stripped):
            in_quoted_history = True

        if in_quoted_history or stripped.startswith(">"):
            kind = "quote"
        elif in_signature or SIGNATURE.match(stripped):
            in_signature = True
            kind = "signature"
        elif first_nonempty and GREETING.match(stripped):
            # Если приветствие и основной текст оказались на одной
            # строке, оставляем строку в теле письма.
            sentence_end = SENTENCE_END.search(stripped)
            if sentence_end and stripped[sentence_end.end():].strip():
                kind = "body"
            else:
                kind = "greeting"
        else:
            kind = "body"

        first_nonempty = False
        if current_kind == kind:
            continue

        if current_kind is not None:
            span = make_span("body_text", current_kind, body, zone_start, line_start)
            if span is not None:
                zones.append(span)

        current_kind = kind
        zone_start = line_start

    if current_kind is not None:
        span = make_span("body_text", current_kind, body, zone_start, len(body))
        if span is not None:
            zones.append(span)

    return zones

def split_zone_sentences(zone: Span, original_text: str) -> list[Span]:
    if zone.kind == "subject":
        return [Span(zone.source, "sentence", zone.start, zone.end, zone.text)]

    sentences = []

    for line in re.finditer(r"[^\n]+", zone.text):
        line_text = line.group()
        line_start = zone.start + line.start()
        sentence_start = line_start

        for boundary in SENTENCE_END.finditer(line_text):
            if (
                boundary.end() < len(line_text)
                and ABBREVIATION.search(line_text[:boundary.end()])
            ):
                continue

            sentence_end = line_start + boundary.end()
            span = make_span(
                zone.source, "sentence", original_text, sentence_start, sentence_end
            )
            if span is not None:
                sentences.append(span)
            sentence_start = sentence_end

        span = make_span(
            zone.source, "sentence", original_text,
            sentence_start, line_start + len(line_text),
        )
        if span is not None:
            sentences.append(span)

    return sentences

def segment_email(subject: str, body_text: str) -> EmailSegments:
    zones = []
    subject_zone = make_span("subject", "subject", subject, 0, len(subject))
    if subject_zone is not None:
        zones.append(subject_zone)

    zones.extend(split_body_zones(body_text))

    sources = {"subject": subject, "body_text": body_text}
    sentences = [
        sentence
        for zone in zones
        for sentence in split_zone_sentences(zone, sources[zone.source])
    ]

    return EmailSegments(zones=zones, sentences=sentences)


PROMPT_HEADINGS = (
    "prompt brief",
    "technical structure",
    "user instructions",
    "divergence instructions",
    "creative steering",
    "creative frame",
    "variation profile",
    "brand context",
    "final output",
)

HEADING_PATTERNS = [
    re.escape(heading).replace(r"\ ", r"\s+")
    for heading in PROMPT_HEADINGS
]

PROMPT_HEADING = re.compile(
    r"={3,}\s*(" + "|".join(HEADING_PATTERNS) + r")\s*={3,}",
    re.IGNORECASE,
)

CONDITIONAL_COMMENT = re.compile(
    r"^\s*(?:\[if\b|\[endif\b|<!\[endif\b)",
    re.IGNORECASE,
)

def find_prompt_sections(text: str) -> set[str]:
    headings = {
        " ".join(match.casefold().split())
        for match in PROMPT_HEADING.findall(text)
    }
    if "prompt brief" in headings and len(headings) >= 3:
        return headings
    return set()

class EvidenceHTMLParser(HtmlTextParser):
    def __init__(self) -> None:
        super().__init__()
        self.comment_count = 0
        self.conditional_count = 0
        self.prompt_in_comments: set[str] = set()

    def handle_comment(self, data: str) -> None:
        self.comment_count += 1
        if CONDITIONAL_COMMENT.match(data):
            self.conditional_count += 1
        else:
            self.prompt_in_comments.update(find_prompt_sections(data))

def collect_eml_evidence(email: ParsedEmail) -> dict:
    parser = EvidenceHTMLParser()
    parser.feed(email.html or "")
    parser.close()

    sources = {
        "text/plain": find_prompt_sections(email.plain_text or ""),
        "text/html": find_prompt_sections("".join(parser.chunks)),
        "html_comment": parser.prompt_in_comments,
    }

    prompt_sources = {
        source: sorted(sections)
        for source, sections in sources.items()
        if sections
    }

    return {
        "structured_prompt_found": bool(prompt_sources),
        "review_recommended": bool(prompt_sources),
        "prompt_sources": prompt_sources,
        "html_comment_count": parser.comment_count,
        "conditional_html_comment_count": parser.conditional_count,
    }


def compare_mime_parts(
    email: ParsedEmail,
    document_model,
    document_score: float | None,
) -> dict:
    plain = clean_text(email.plain_text or "")

    result = {
        "body_source": (
            "text/plain" if plain else "text/html" if email.body_text else None
        ),
        "status": "no_text",
        "verdict_disagreement": False,
        "parts": {},
    }

    if document_score is None:
        return result

    threshold = document_model.threshold

    def assessment(score: float) -> dict:
        return {
            "score": float(score),
            "verdict": "AI-Generated" if score >= threshold else "Human-Written",
        }

    result["threshold"] = threshold
    result["parts"][result["body_source"]] = assessment(document_score)
    result["status"] = "one_text_part"

    if not plain or not email.html:
        return result

    parser = HtmlTextParser()
    parser.feed(email.html)
    parser.close()
    html_text = clean_text("".join(parser.chunks))

    if not html_text:
        return result

    if plain.split() == html_text.split():
        result["status"] = "same_text"
        result["parts"]["text/html"] = assessment(document_score)
        return result

    html_score = document_model.score([html_text])[0]
    result["parts"]["text/html"] = assessment(html_score)
    result["status"] = "compared"
    result["verdict_disagreement"] = (
        result["parts"]["text/plain"]["verdict"]
        != result["parts"]["text/html"]["verdict"]
    )
    return result
