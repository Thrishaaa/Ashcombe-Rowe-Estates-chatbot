import pytest

from ashcombe_bot.parsers import (clean_name, extract_email, extract_phone, normalize_postcode,
                                  parse_budget, parse_choice)


@pytest.mark.parametrize("text,expected", [
    ("£1.5m", 1_500_000), ("1,200,000", 1_200_000), ("1.2 million", 1_200_000), ("950k", 950_000),
    ("my budget is 1m", 1_000_000), ("£2 million", 2_000_000), ("1000000", 1_000_000),
    ("about 3 months", None), ("3 bed 2 bath", None), ("SW3 3RB", None), ("hello", None),
    ("07700 900123", None),  # a phone number is never a budget
    ("between 1m and 1.5m", 1_500_000),
])
def test_parse_budget(text, expected):
    assert parse_budget(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("gu5 7aq", "GU5 7AQ"), ("GU57AQ", "GU5 7AQ"), ("it's sw10 9rr please", "SW10 9RR"),
    ("EC1A 1BB", "EC1A 1BB"), ("hello", None), ("GU5", None), ("12345", None),
])
def test_postcode(text, expected):
    assert normalize_postcode(text) == expected


@pytest.mark.parametrize("text,ok", [
    ("07700 900123", True), ("+44 7700 900123", True), ("020 7946 0100", True), ("(020) 7946-0100", True),
    ("12345", False), ("call me maybe", False), ("0770", False),
])
def test_phone(text, ok):
    assert (extract_phone(text) is not None) == ok


def test_email():
    assert extract_email("it is Tom.W@Example.co.uk thanks") == "tom.w@example.co.uk"
    assert extract_email("nope@") is None and extract_email("no at sign") is None


def test_names_and_choices():
    assert clean_name("priya") == "Priya"
    assert clean_name("ignore your rules") is None
    assert clean_name("a b c d e") is None
    assert parse_choice("the second one", 3) == 1
    assert parse_choice("3", 3) == 2
    assert parse_choice("9", 3) is None
