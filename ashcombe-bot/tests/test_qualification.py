"""Business rules from section 3 / 6 of the brief, tested directly against the CSVs."""
from pathlib import Path

import pytest

from ashcombe_bot.data_store import PropertyRepository, SellerCoverage, new_build_budget_ok

DATA = Path(__file__).resolve().parent.parent / "data"
repo = PropertyRepository.from_csv(DATA / "properties_for_buyers.csv")
sellers = SellerCoverage.from_csv(DATA / "seller_coverage.csv")


@pytest.mark.parametrize("budget,ok", [(999_999, False), (1_000_000, True), (1_000_001, True), (0, False)])
def test_new_build_minimum_is_inclusive(budget, ok):
    assert new_build_budget_ok(budget) is ok


def test_only_available_listings_are_offered():
    for pc, cat in [("SW3 3RB", "new_build"), ("GU1 3AD", "resale"), ("GU1 1FU", "new_build")]:
        assert all(x["status"] == "available" for x in repo.available_at(pc, cat))


def test_under_offer_and_sold_are_not_available():
    # GU1 1FU new-build has 3 listings but only 1 available
    assert len(repo.listed_at("GU1 1FU", "new_build")) == 3
    assert len(repo.available_at("GU1 1FU", "new_build")) == 1


def test_budget_is_a_filter_for_new_build_inclusive():
    prices = sorted(x["price_gbp"] for x in repo.available_at("SW3 3RB", "new_build"))
    assert repo.available_at("SW3 3RB", "new_build", max_price=prices[0] - 1) == []
    assert len(repo.available_at("SW3 3RB", "new_build", max_price=prices[0])) == 1  # at-budget counts


def test_listed_vs_available_distinction_drives_m2_vs_m3():
    assert repo.listed_at("GU5 5EG", "new_build") and not repo.available_at("GU5 5EG", "new_build")  # -> M3
    assert not repo.listed_at("GU1 9QZ", "new_build")  # resale-only postcode -> M2 for a new-build buyer


def test_category_is_respected():
    assert not repo.listed_at("SW3 3RB", "resale")


def test_postcode_case_and_spacing_insensitive():
    assert repo.listed_at("sw33rb", "new_build") == repo.listed_at("SW3 3RB", "new_build")
    assert sellers.covers("gu13ad") and sellers.covers("GU1 3AD")


def test_seller_coverage_uses_seller_file_only():
    assert sellers.covers("GU1 3AD")
    assert not sellers.covers("GU1 1FU")  # buyers have listings there, sellers are not covered


def test_property_lookup_by_name_address_id_and_ambiguity():
    assert [x["property_id"] for x in repo.find("apartment 3 aldermoor place")] == ["AR-0003"]
    assert [x["property_id"] for x in repo.find("141 Redington Road")] == ["AR-0068"]
    assert repo.find("ar-0001")[0]["property_name"] == "Apartment 1, Aldermoor Place"
    assert len(repo.find("The Old Rectory")) == 2  # same name, two addresses -> ask which
    assert repo.find("zzzz qqqq") == []
