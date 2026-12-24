import logging
import os

import uvicorn


class PublicUrlFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if str(record.msg).startswith("Uvicorn running on "):
            public_url = os.environ.get(
                "APP_PUBLIC_URL", "http://127.0.0.1:8001"
            )
            record.msg = "Открой приложение: %s"
            record.args = (public_url,)
            record.__dict__.pop("color_message", None)
        return True


if __name__ == "__main__":
    config = uvicorn.Config("web.web_app:app", host="0.0.0.0", port=8000)
    logging.getLogger("uvicorn.error").addFilter(PublicUrlFilter())
    uvicorn.Server(config).run()