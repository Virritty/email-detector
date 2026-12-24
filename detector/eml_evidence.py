import re

from detector.eml_parser import HtmlTextParser, ParsedEmail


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
