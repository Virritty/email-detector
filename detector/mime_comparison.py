from detector.eml_parser import HtmlTextParser, ParsedEmail, clean_text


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
