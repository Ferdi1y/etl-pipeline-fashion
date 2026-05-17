import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_URL = "https://fashion-studio.dicoding.dev"


def fetch_page(url: str, retries: int = 3) -> BeautifulSoup | None:
    """
    Fetch a single page and return BeautifulSoup object.
    
    Args:
        url: URL to fetch
        retries: Number of retry attempts
    
    Returns:
        BeautifulSoup object or None if failed
    
    Raises:
        requests.exceptions.RequestException: If all retries fail
    """
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            return BeautifulSoup(response.text, "html.parser")
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error on {url} (attempt {attempt}/{retries}): {e}")
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error on {url} (attempt {attempt}/{retries}): {e}")
        except requests.exceptions.Timeout as e:
            logger.error(f"Timeout on {url} (attempt {attempt}/{retries}): {e}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error on {url} (attempt {attempt}/{retries}): {e}")
        
        if attempt < retries:
            time.sleep(2)
    
    logger.warning(f"Failed to fetch {url} after {retries} attempts")
    return None


def parse_products(soup: BeautifulSoup, timestamp: str) -> list[dict]:
    """
    Parse product cards from a BeautifulSoup page object.
    
    Args:
        soup: BeautifulSoup object of a page
        timestamp: Timestamp string when scraping started
    
    Returns:
        List of product dictionaries
    
    Raises:
        AttributeError: If page structure is unexpected
        ValueError: If product data cannot be parsed
    """
    products = []
    
    try:
        product_cards = soup.find_all("div", class_="collection-card")
        
        if not product_cards:
            logger.warning("No product cards found on page")
            return products
        
        for card in product_cards:
            try:
                product = {}

                # Title
                title_el = card.find("h3", class_="product-title")
                product["Title"] = title_el.get_text(strip=True) if title_el else None

                # Price
                price_el = card.find("span", class_="price")
                product["Price"] = price_el.get_text(strip=True) if price_el else None

                # Rating
                rating_el = card.find("p", string=lambda t: t and "Rating" in t)
                product["Rating"] = rating_el.get_text(strip=True) if rating_el else None

                # Colors
                colors_el = card.find("p", string=lambda t: t and "Colors" in t)
                product["Colors"] = colors_el.get_text(strip=True) if colors_el else None

                # Size
                size_el = card.find("p", string=lambda t: t and "Size" in t)
                product["Size"] = size_el.get_text(strip=True) if size_el else None

                # Gender
                gender_el = card.find("p", string=lambda t: t and "Gender" in t)
                product["Gender"] = gender_el.get_text(strip=True) if gender_el else None

                # Timestamp
                product["timestamp"] = timestamp

                products.append(product)

            except (AttributeError, ValueError) as e:
                logger.warning(f"Error parsing product card: {e}")
                continue

    except AttributeError as e:
        logger.error(f"Unexpected page structure: {e}")
        raise

    return products


def scrape_all_pages(base_url: str = BASE_URL, total_pages: int = 50) -> list[dict]:
    """
    Scrape all pages from the fashion studio website.
    
    Args:
        base_url: Base URL of the website
        total_pages: Total number of pages to scrape
    
    Returns:
        List of all raw product dictionaries
    
    Raises:
        ValueError: If base_url is empty or total_pages < 1
    """
    if not base_url:
        raise ValueError("base_url cannot be empty")
    if total_pages < 1:
        raise ValueError("total_pages must be at least 1")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    all_products = []

    logger.info(f"Starting scraping of {total_pages} pages from {base_url}")

    for page_num in range(1, total_pages + 1):
        url = base_url if page_num == 1 else f"{base_url}/page{page_num}"
        logger.info(f"Scraping page {page_num}/{total_pages}: {url}")

        soup = fetch_page(url)
        if soup is None:
            logger.warning(f"Skipping page {page_num} due to fetch failure")
            continue

        products = parse_products(soup, timestamp)
        all_products.extend(products)
        logger.info(f"Page {page_num}: {len(products)} products found (total: {len(all_products)})")

        time.sleep(0.5)  # polite delay

    logger.info(f"Scraping complete. Total raw products: {len(all_products)}")
    return all_products


def extract() -> pd.DataFrame:
    """
    Main extract function: scrape website and return raw DataFrame.
    
    Returns:
        Raw pandas DataFrame with scraped data
    
    Raises:
        RuntimeError: If scraping returns no data
    """
    try:
        raw_data = scrape_all_pages()

        if not raw_data:
            raise RuntimeError("No data was scraped. Check the website or network connection.")

        df = pd.DataFrame(raw_data)
        logger.info(f"Extraction complete. DataFrame shape: {df.shape}")
        return df

    except RuntimeError:
        raise
    except Exception as e:
        logger.error(f"Unexpected error during extraction: {e}")
        raise RuntimeError(f"Extraction failed: {e}") from e
