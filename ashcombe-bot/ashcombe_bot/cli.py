"""Command-line chat:  python -m ashcombe_bot.cli"""
from __future__ import annotations

import logging
import os
import uuid

from .graph import build_chatbot


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"), format="%(levelname)s %(name)s: %(message)s")
    bot = build_chatbot()
    thread = str(uuid.uuid4())
    print(f"Bot: {bot.greeting}   (type 'quit' to exit)\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit"}:
            break
        print(f"\nBot: {bot.chat(thread, text)}\n")


if __name__ == "__main__":
    main()
