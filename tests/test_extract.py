import pytest
from unittest.mock import patch, MagicMock
from bs4 import BeautifulSoup
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.extract import fetch_page, parse_products, scrape_all_pages, extract


# ─── Helpers ────────────────────────────────────────────────────────────────

SAMPLE_HTML = """
<html><body>
  <div class="collection-card">
    <h3 class="product-title">Cool T-Shirt</h3>
    <span class="price">$29.99</span>
    <p>Rating: 4.5 / 5</p>
    <p>3 Colors</p>
    <p>Size: M</p>
    <p>Gender: Men</p>
  </div>
  <div class="collection-card">
    <h3 class="product-title">Summer Dress</h3>
    <span class="price">$49.99</span>
    <p>Rating: 3.8 / 5</p>
    <p>5 Colors</p>
    <p>Size: L</p>
    <p>Gender: Women</p>
  </div>
</body></html>
"""

EMPTY_HTML = "<html><body></body></html>"


def make_soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


# ─── fetch_page ─────────────────────────────────────────────────────────────

class TestFetchPage:
    @patch("utils.extract.requests.get")
    def test_returns_soup_on_success(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_HTML
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = fetch_page("https://example.com")
        assert result is not None
        assert isinstance(result, BeautifulSoup)

    @patch("utils.extract.requests.get")
    def test_returns_none_after_all_retries_fail(self, mock_get):
        import requests as req_lib
        mock_get.side_effect = req_lib.exceptions.ConnectionError("fail")

        result = fetch_page("https://example.com", retries=2)
        assert result is None
        assert mock_get.call_count == 2

    @patch("utils.extract.requests.get")
    def test_retries_on_http_error(self, mock_get):
        import requests as req_lib
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = req_lib.exceptions.HTTPError("404")
        mock_get.return_value = mock_resp

        result = fetch_page("https://example.com", retries=3)
        assert result is None
        assert mock_get.call_count == 3

    @patch("utils.extract.requests.get")
    def test_retries_on_timeout(self, mock_get):
        import requests as req_lib
        mock_get.side_effect = req_lib.exceptions.Timeout("timeout")

        result = fetch_page("https://example.com", retries=2)
        assert result is None

    @patch("utils.extract.requests.get")
    def test_retries_on_request_exception(self, mock_get):
        import requests as req_lib
        mock_get.side_effect = req_lib.exceptions.RequestException("error")

        result = fetch_page("https://example.com", retries=2)
        assert result is None


# ─── parse_products ──────────────────────────────────────────────────────────

class TestParseProducts:
    def test_parses_two_products(self):
        soup = make_soup(SAMPLE_HTML)
        products = parse_products(soup, "2024-01-01 00:00:00")
        assert len(products) == 2

    def test_product_fields_present(self):
        soup = make_soup(SAMPLE_HTML)
        products = parse_products(soup, "2024-01-01 00:00:00")
        p = products[0]
        assert "Title" in p
        assert "Price" in p
        assert "Rating" in p
        assert "Colors" in p
        assert "Size" in p
        assert "Gender" in p
        assert "timestamp" in p

    def test_title_value(self):
        soup = make_soup(SAMPLE_HTML)
        products = parse_products(soup, "ts")
        assert products[0]["Title"] == "Cool T-Shirt"

    def test_price_value(self):
        soup = make_soup(SAMPLE_HTML)
        products = parse_products(soup, "ts")
        assert products[0]["Price"] == "$29.99"

    def test_timestamp_set(self):
        soup = make_soup(SAMPLE_HTML)
        ts = "2024-06-01 10:00:00"
        products = parse_products(soup, ts)
        assert all(p["timestamp"] == ts for p in products)

    def test_empty_page_returns_empty_list(self):
        soup = make_soup(EMPTY_HTML)
        products = parse_products(soup, "ts")
        assert products == []

    def test_missing_title_returns_none(self):
        html = """
        <html><body>
          <div class="collection-card">
            <span class="price">$10.00</span>
            <p>Rating: 4.0 / 5</p>
            <p>2 Colors</p>
            <p>Size: S</p>
            <p>Gender: Unisex</p>
          </div>
        </body></html>
        """
        soup = make_soup(html)
        products = parse_products(soup, "ts")
        assert products[0]["Title"] is None


# ─── scrape_all_pages ────────────────────────────────────────────────────────

class TestScrapeAllPages:
    def test_raises_on_empty_base_url(self):
        with pytest.raises(ValueError, match="base_url cannot be empty"):
            scrape_all_pages(base_url="", total_pages=1)

    def test_raises_on_zero_pages(self):
        with pytest.raises(ValueError, match="total_pages must be at least 1"):
            scrape_all_pages(base_url="https://example.com", total_pages=0)

    @patch("utils.extract.fetch_page")
    @patch("utils.extract.time.sleep")
    def test_scrapes_multiple_pages(self, mock_sleep, mock_fetch):
        soup = make_soup(SAMPLE_HTML)
        mock_fetch.return_value = soup

        results = scrape_all_pages("https://example.com", total_pages=3)
        # 2 products per page × 3 pages = 6
        assert len(results) == 6
        assert mock_fetch.call_count == 3

    @patch("utils.extract.fetch_page")
    @patch("utils.extract.time.sleep")
    def test_skips_failed_pages(self, mock_sleep, mock_fetch):
        soup = make_soup(SAMPLE_HTML)
        mock_fetch.side_effect = [None, soup, None]

        results = scrape_all_pages("https://example.com", total_pages=3)
        assert len(results) == 2  # only page 2 succeeded

    @patch("utils.extract.fetch_page")
    @patch("utils.extract.time.sleep")
    def test_page1_uses_base_url(self, mock_sleep, mock_fetch):
        mock_fetch.return_value = make_soup(EMPTY_HTML)
        scrape_all_pages("https://example.com", total_pages=2)
        calls = [c.args[0] for c in mock_fetch.call_args_list]
        assert calls[0] == "https://example.com"
        assert "page2" in calls[1]


# ─── extract ─────────────────────────────────────────────────────────────────

class TestExtract:
    @patch("utils.extract.scrape_all_pages")
    def test_returns_dataframe(self, mock_scrape):
        mock_scrape.return_value = [
            {"Title": "A", "Price": "$10", "Rating": "4.0 / 5",
             "Colors": "2 Colors", "Size": "Size: M", "Gender": "Gender: Men",
             "timestamp": "2024-01-01"}
        ]
        import pandas as pd
        df = extract()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    @patch("utils.extract.scrape_all_pages")
    def test_raises_on_empty_result(self, mock_scrape):
        mock_scrape.return_value = []
        with pytest.raises(RuntimeError, match="No data was scraped"):
            extract()

    @patch("utils.extract.scrape_all_pages")
    def test_dataframe_has_expected_columns(self, mock_scrape):
        mock_scrape.return_value = [
            {"Title": "A", "Price": "$10", "Rating": "4.0 / 5",
             "Colors": "2 Colors", "Size": "Size: M", "Gender": "Gender: Men",
             "timestamp": "2024-01-01"}
        ]
        df = extract()
        for col in ["Title", "Price", "Rating", "Colors", "Size", "Gender", "timestamp"]:
            assert col in df.columns
