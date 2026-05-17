import pandas as pd
import logging
import re

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

EXCHANGE_RATE = 16000  # 1 USD = Rp16.000


def clean_price(price_str) -> float | None:
    """
    Convert price string (e.g. '$29.99') to float in Rupiah.
    
    Args:
        price_str: Raw price string from scraping
    
    Returns:
        Price in Rupiah as float, or None if invalid
    
    Raises:
        TypeError: If price_str is not a string or None
    """
    try:
        if pd.isna(price_str) or price_str is None:
            return None
        price_str = str(price_str).strip()
        # Remove currency symbol and commas
        price_str = price_str.replace("$", "").replace(",", "").strip()
        usd = float(price_str)
        return usd * EXCHANGE_RATE
    except (ValueError, AttributeError):
        return None


def clean_rating(rating_str) -> float | None:
    """
    Extract float rating from string like '4.5 / 5' or 'Rating: 4.5'.
    
    Args:
        rating_str: Raw rating string from scraping
    
    Returns:
        Rating as float, or None if invalid
    """
    try:
        if pd.isna(rating_str) or rating_str is None:
            return None
        rating_str = str(rating_str)
        # Extract first float number found
        match = re.search(r'\d+\.\d+|\d+', rating_str)
        if match:
            val = float(match.group())
            # Valid rating range 0-5
            if 0 <= val <= 5:
                return val
        return None
    except (ValueError, AttributeError):
        return None


def clean_colors(colors_str) -> int | None:
    """
    Extract integer number of colors from string like '3 Colors'.
    
    Args:
        colors_str: Raw colors string from scraping
    
    Returns:
        Number of colors as int, or None if invalid
    """
    try:
        if pd.isna(colors_str) or colors_str is None:
            return None
        match = re.search(r'\d+', str(colors_str))
        if match:
            return int(match.group())
        return None
    except (ValueError, AttributeError):
        return None


def clean_size(size_str) -> str | None:
    """
    Extract size from string like 'Size: M' -> 'M'.
    
    Args:
        size_str: Raw size string from scraping
    
    Returns:
        Size as string, or None if invalid
    """
    try:
        if pd.isna(size_str) or size_str is None:
            return None
        size_str = str(size_str).strip()
        # Remove 'Size:' prefix
        size_str = re.sub(r'(?i)size\s*:\s*', '', size_str).strip()
        return size_str if size_str else None
    except AttributeError:
        return None


def clean_gender(gender_str) -> str | None:
    """
    Extract gender from string like 'Gender: Men' -> 'Men'.
    
    Args:
        gender_str: Raw gender string from scraping
    
    Returns:
        Gender as string, or None if invalid
    """
    try:
        if pd.isna(gender_str) or gender_str is None:
            return None
        gender_str = str(gender_str).strip()
        # Remove 'Gender:' prefix
        gender_str = re.sub(r'(?i)gender\s*:\s*', '', gender_str).strip()
        return gender_str if gender_str else None
    except AttributeError:
        return None


def remove_invalid_titles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with invalid product titles like 'Unknown Product'.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with invalid titles removed
    
    Raises:
        KeyError: If 'Title' column does not exist
    """
    if "Title" not in df.columns:
        raise KeyError("Column 'Title' not found in DataFrame")
    
    before = len(df)
    df = df[~df["Title"].str.contains("Unknown Product", na=True, case=False)]
    removed = before - len(df)
    if removed > 0:
        logger.info(f"Removed {removed} rows with invalid titles")
    return df


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main transform function: clean and type-cast all columns.
    
    Args:
        df: Raw DataFrame from extract step
    
    Returns:
        Cleaned and transformed DataFrame
    
    Raises:
        ValueError: If df is empty or required columns are missing
        KeyError: If expected columns are absent
    """
    try:
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty or None")

        required_cols = {"Title", "Price", "Rating", "Colors", "Size", "Gender"}
        missing = required_cols - set(df.columns)
        if missing:
            raise KeyError(f"Missing columns in DataFrame: {missing}")

        logger.info(f"Starting transformation. Input shape: {df.shape}")
        df = df.copy()

        # Remove invalid titles
        df = remove_invalid_titles(df)

        # Clean each column
        df["Price"] = df["Price"].apply(clean_price)
        df["Rating"] = df["Rating"].apply(clean_rating)
        df["Colors"] = df["Colors"].apply(clean_colors)
        df["Size"] = df["Size"].apply(clean_size)
        df["Gender"] = df["Gender"].apply(clean_gender)

        # Drop rows with any null values
        before = len(df)
        df.dropna(inplace=True)
        logger.info(f"Dropped {before - len(df)} rows with null values")

        # Drop duplicates
        before = len(df)
        df.drop_duplicates(inplace=True)
        logger.info(f"Dropped {before - len(df)} duplicate rows")

        # Enforce types
        df["Price"] = df["Price"].astype(float)
        df["Rating"] = df["Rating"].astype(float)
        df["Colors"] = df["Colors"].astype(int)
        df["Size"] = df["Size"].astype(str)
        df["Gender"] = df["Gender"].astype(str)
        df["Title"] = df["Title"].astype(str)

        df.reset_index(drop=True, inplace=True)
        logger.info(f"Transformation complete. Output shape: {df.shape}")
        return df

    except (ValueError, KeyError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error during transformation: {e}")
        raise RuntimeError(f"Transformation failed: {e}") from e
