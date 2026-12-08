import email
from email import policy
from email.header import decode_header
import os

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff")


def decode_filename(raw_name):
    if not raw_name:
        return None

    parts = decode_header(raw_name)
    result = ""
    for content, encoding in parts:
        if isinstance(content, bytes):
            result += content.decode(encoding or "utf-8", errors="replace")
        else:
            result += content
    return result


def is_image_part(part):
    content_type = (part.get_content_type() or "").lower()

    if content_type.startswith("image/"):
        return True

    if content_type == "application/octet-stream":
        filename = decode_filename(part.get_filename())
        if filename and filename.lower().endswith(IMAGE_EXTENSIONS):
            return True

    return False


def get_unique_path(directory, filename):
    base, ext = os.path.splitext(filename)
    safe_base = base or "image"
    candidate = os.path.join(directory, f"{safe_base}{ext}")
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{safe_base}_{counter}{ext}")
        counter += 1
    return candidate


def parse_eml(filepath):
    result = {
        "subject": "",
        "text": "",
        "html": "",
        "images": [],
    }

    with open(filepath, "rb") as f:
        msg = email.message_from_binary_file(f, policy=policy.default)

    raw_subject = msg.get("subject")
    if raw_subject:
        subject_parts = decode_header(raw_subject)
        subject_text = ""
        for s_part, s_enc in subject_parts:
            if isinstance(s_part, bytes):
                subject_text += s_part.decode(s_enc or "utf-8", errors="replace")
            else:
                subject_text += s_part
        result["subject"] = subject_text

    name = os.path.splitext(os.path.basename(filepath))[0]
    img_dir = os.path.join("output", name)
    os.makedirs(img_dir, exist_ok=True)

    text_parts = []
    html_parts = []

    for part in msg.walk():
        content_type = (part.get_content_type() or "").lower()

        if content_type == "text/plain":
            payload = part.get_payload(decode=True)
            if payload:
                decoded = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
                text_parts.append(decoded)

        elif content_type == "text/html":
            payload = part.get_payload(decode=True)
            if payload:
                decoded = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
                html_parts.append(decoded)

        elif is_image_part(part):
            raw_filename = part.get_filename()
            filename = os.path.basename(decode_filename(raw_filename) or "image_unknown")
            img_path = get_unique_path(img_dir, filename)

            img_data = part.get_payload(decode=True)
            if img_data:
                with open(img_path, "wb") as img:
                    img.write(img_data)
                result["images"].append(img_path)

    result["text"] = "\n".join(text_parts)
    result["html"] = "\n".join(html_parts)

    return result