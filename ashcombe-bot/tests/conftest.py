from pathlib import Path

import pytest

from ashcombe_bot.config import Settings
from ashcombe_bot.embeddings import HashingEmbeddings
from ashcombe_bot.graph import build_chatbot

DATA = Path(__file__).resolve().parent.parent / "data"


def offline_settings(tmp_path) -> Settings:
    """No API key -> rule-based NLU + offline hashing embeddings: tests never touch the network."""
    return Settings("openai", "none", None, None, "hash", "hashing", None, DATA, tmp_path / "leads.jsonl")


class Convo:
    def __init__(self, bot, thread="t1"):
        self.bot, self.thread = bot, thread

    def say(self, *messages: str) -> str:
        reply = ""
        for msg in messages:
            reply = self.bot.chat(self.thread, msg)
        return reply

    @property
    def session(self):
        return self.bot.session(self.thread)


@pytest.fixture
def leads():
    return []


@pytest.fixture
def bot(tmp_path, leads):
    return build_chatbot(offline_settings(tmp_path), embeddings=HashingEmbeddings(), lead_sink=leads.append)


@pytest.fixture
def chat(bot):
    return Convo(bot)
