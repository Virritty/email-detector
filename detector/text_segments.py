from dataclasses import dataclass
import re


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

if __name__ == "__main__":
    subject = "Встреча в пятницу"
    body = (
        "Добрый день!\n\n"
        "Встречаемся в г. Новосибирске. Начало в 10:30.\n"
        "Подтвердите, пожалуйста, участие.\n\n"
        "С уважением,\n"
        "Анна\n\n"
        "> Сможете прийти?"
    )

    result = segment_email(subject, body)
    sources = {"subject": subject, "body_text": body}

    print("Зоны")
    for zone in result.zones:
        assert sources[zone.source][zone.start:zone.end] == zone.text
        print(f"{zone.source} {zone.kind} [{zone.start}, {zone.end}) {zone.text!r}")

    print("\nПредложения")
    for sentence in result.sentences:
        assert sources[sentence.source][sentence.start:sentence.end] == sentence.text
        print(f"{sentence.source} [{sentence.start}, {sentence.end}) {sentence.text!r}")
