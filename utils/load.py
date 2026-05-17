import pandas as pd
import logging
import os

try:
    import gspread
    from google.oauth2.service_account import Credentials
    GSPREAD_AVAILABLE = True
except ImportError:
    GSPREAD_AVAILABLE = False

try:
    from sqlalchemy import create_engine
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_to_csv(df: pd.DataFrame, filepath: str = "products.csv") -> str:
    """
    Save DataFrame to a CSV file.

    Args:
        df: Cleaned DataFrame to save
        filepath: Output CSV file path

    Returns:
        Absolute path of the saved file

    Raises:
        ValueError: If df is empty or None
        IOError: If file cannot be written
    """
    try:
        if df is None or df.empty:
            raise ValueError("DataFrame is empty or None; nothing to save to CSV")

        df.to_csv(filepath, index=False)
        abs_path = os.path.abspath(filepath)
        logger.info(f"Data saved to CSV: {abs_path} ({len(df)} rows)")
        return abs_path

    except ValueError:
        raise
    except OSError as e:
        logger.error(f"Failed to write CSV file '{filepath}': {e}")
        raise IOError(f"Cannot write CSV to '{filepath}': {e}") from e
    except Exception as e:
        logger.error(f"Unexpected error saving CSV: {e}")
        raise


def load_to_google_sheets(
    df: pd.DataFrame,
    spreadsheet_name: str = "Fashion Studio ETL",
    worksheet_name: str = "Products",
    credentials_file: str = "google-sheets-api.json",
) -> str:
    """
    Save DataFrame to Google Sheets.

    Args:
        df: Cleaned DataFrame to save
        spreadsheet_name: Name of the Google Spreadsheet
        worksheet_name: Name of the worksheet tab
        credentials_file: Path to service account JSON credentials

    Returns:
        URL of the Google Spreadsheet

    Raises:
        ValueError: If df is empty or None
        FileNotFoundError: If credentials file does not exist
        ImportError: If gspread / google-auth not installed
        RuntimeError: If Google Sheets API call fails
    """
    if not GSPREAD_AVAILABLE:
        raise ImportError("gspread / google-auth not installed. Run: pip install gspread google-auth")

    try:
        if df is None or df.empty:
            raise ValueError("DataFrame is empty or None; nothing to save to Google Sheets")

        if not os.path.exists(credentials_file):
            raise FileNotFoundError(f"Google Sheets credentials file not found: '{credentials_file}'")

        scopes = [
            "https://spreadsheets.google.com/feeds",
            "https://www.googleapis.com/auth/drive",
        ]
        creds = Credentials.from_service_account_file(credentials_file, scopes=scopes)
        client = gspread.authorize(creds)

        try:
            spreadsheet = client.open(spreadsheet_name)
            logger.info(f"Opened existing spreadsheet: '{spreadsheet_name}'")
        except gspread.SpreadsheetNotFound:
            spreadsheet = client.create(spreadsheet_name)
            spreadsheet.share(None, perm_type="anyone", role="writer")
            logger.info(f"Created new spreadsheet: '{spreadsheet_name}'")

        try:
            worksheet = spreadsheet.worksheet(worksheet_name)
            worksheet.clear()
        except gspread.WorksheetNotFound:
            worksheet = spreadsheet.add_worksheet(
                title=worksheet_name, rows=len(df) + 10, cols=len(df.columns) + 2
            )

        header = df.columns.tolist()
        rows = df.astype(str).values.tolist()
        worksheet.update([header] + rows)

        url = spreadsheet.url
        logger.info(f"Data saved to Google Sheets: {url} ({len(df)} rows)")
        return url

    except (ValueError, FileNotFoundError, ImportError):
        raise
    except Exception as e:
        logger.error(f"Google Sheets error: {e}")
        raise RuntimeError(f"Failed to save to Google Sheets: {e}") from e


def load_to_postgresql(
    df: pd.DataFrame,
    table_name: str = "fashion_products",
    db_config: dict | None = None,
) -> int:
    """
    Save DataFrame to a PostgreSQL table.

    Args:
        df: Cleaned DataFrame to save
        table_name: Target table name
        db_config: Dict with keys host, port, database, user, password

    Returns:
        Number of rows inserted

    Raises:
        ValueError: If df is empty/None or db_config is missing/incomplete
        ImportError: If sqlalchemy not installed
        RuntimeError: If database operation fails
    """
    if not SQLALCHEMY_AVAILABLE:
        raise ImportError("sqlalchemy not installed. Run: pip install sqlalchemy psycopg2-binary")

    try:
        if df is None or df.empty:
            raise ValueError("DataFrame is empty or None; nothing to save to PostgreSQL")

        if not db_config:
            raise ValueError("db_config must be provided with host, port, database, user, password")

        required_keys = {"host", "port", "database", "user", "password"}
        missing = required_keys - set(db_config.keys())
        if missing:
            raise ValueError(f"db_config is missing keys: {missing}")

        conn_str = (
            f"postgresql+psycopg2://{db_config['user']}:{db_config['password']}"
            f"@{db_config['host']}:{db_config['port']}/{db_config['database']}"
        )
        engine = create_engine(conn_str)
        df.to_sql(table_name, engine, if_exists="replace", index=False)
        row_count = len(df)
        logger.info(f"Data saved to PostgreSQL table '{table_name}' ({row_count} rows)")
        return row_count

    except (ValueError, ImportError):
        raise
    except Exception as e:
        logger.error(f"PostgreSQL error: {e}")
        raise RuntimeError(f"Failed to save to PostgreSQL: {e}") from e


def load(
    df: pd.DataFrame,
    csv_path: str = "products.csv",
    use_google_sheets: bool = False,
    use_postgresql: bool = False,
    google_sheets_credentials: str = "google-sheets-api.json",
    spreadsheet_name: str = "Fashion Studio ETL",
    db_config: dict | None = None,
) -> dict:
    """
    Main load function: save DataFrame to one or more repositories.

    Args:
        df: Cleaned DataFrame to load
        csv_path: Path for CSV output
        use_google_sheets: Whether to also load to Google Sheets
        use_postgresql: Whether to also load to PostgreSQL
        google_sheets_credentials: Path to GSheets service account JSON
        spreadsheet_name: Google Spreadsheet name
        db_config: PostgreSQL connection config dict

    Returns:
        Dict with results for each destination attempted

    Raises:
        ValueError: If df is empty or None
    """
    if df is None or df.empty:
        raise ValueError("DataFrame is empty or None; nothing to load")

    results = {}

    # Always save to CSV
    try:
        csv_abs = load_to_csv(df, filepath=csv_path)
        results["csv"] = {"status": "success", "path": csv_abs}
    except Exception as e:
        logger.error(f"CSV load failed: {e}")
        results["csv"] = {"status": "failed", "error": str(e)}

    # Optionally save to Google Sheets
    if use_google_sheets:
        try:
            url = load_to_google_sheets(
                df,
                spreadsheet_name=spreadsheet_name,
                credentials_file=google_sheets_credentials,
            )
            results["google_sheets"] = {"status": "success", "url": url}
        except Exception as e:
            logger.error(f"Google Sheets load failed: {e}")
            results["google_sheets"] = {"status": "failed", "error": str(e)}

    # Optionally save to PostgreSQL
    if use_postgresql:
        try:
            rows = load_to_postgresql(df, db_config=db_config)
            results["postgresql"] = {"status": "success", "rows_inserted": rows}
        except Exception as e:
            logger.error(f"PostgreSQL load failed: {e}")
            results["postgresql"] = {"status": "failed", "error": str(e)}

    return results
