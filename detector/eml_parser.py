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
