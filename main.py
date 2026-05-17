import logging
from utils.extract import extract
from utils.transform import transform
from utils.load import load

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_pipeline(
    csv_path: str = "products.csv",
    use_google_sheets: bool = False,
    use_postgresql: bool = False,
    google_sheets_credentials: str = "google-sheets-api.json",
    spreadsheet_name: str = "Fashion Studio ETL",
    db_config: dict | None = None,
) -> dict:
    
    logger.info("=" * 60)
    logger.info("ETL PIPELINE STARTED")
    logger.info("=" * 60)

    # EXTRACT
    logger.info("[1/3] EXTRACT: Scraping data from Fashion Studio...")
    raw_df = extract()
    logger.info(f"       Raw data shape: {raw_df.shape}")

    # TRANSFORM
    logger.info("[2/3] TRANSFORM: Cleaning and transforming data...")
    clean_df = transform(raw_df)
    logger.info(f"       Clean data shape: {clean_df.shape}")

    # LOAD
    logger.info("[3/3] LOAD: Saving data to repository/repositories...")
    results = load(
        clean_df,
        csv_path=csv_path,
        use_google_sheets=use_google_sheets,
        use_postgresql=use_postgresql,
        google_sheets_credentials=google_sheets_credentials,
        spreadsheet_name=spreadsheet_name,
        db_config=db_config,
    )

    logger.info("=" * 60)
    logger.info("ETL PIPELINE COMPLETE")
    for dest, result in results.items():
        status = result.get("status", "unknown")
        logger.info(f"  [{dest}] {status.upper()}")
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    run_pipeline(
        csv_path="products.csv",
        use_google_sheets=False,   # set True and provide credentials
        use_postgresql=False,       # set True and provide db_confi
    )
