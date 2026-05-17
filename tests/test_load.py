import pytest
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import patch, MagicMock
from utils.load import load_to_csv, load_to_google_sheets, load_to_postgresql, load


# ─── Helpers ─────────────────────────────────────────────────────────────────

SIZES = ["XS", "S", "M", "L", "XL", "XXL", "S", "M", "L", "XL"]
GENDERS = ["Men", "Women", "Unisex", "Men", "Women", "Unisex", "Men", "Women", "Unisex", "Men"]


def make_df(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "Title": [f"Product {i}" for i in range(n)],
        "Price": [float(10000 + i * 1000) for i in range(n)],
        "Rating": [4.0 + (i % 5) * 0.1 for i in range(n)],
        "Colors": [(i % 5) + 1 for i in range(n)],
        "Size": [SIZES[i % len(SIZES)] for i in range(n)],
        "Gender": [GENDERS[i % len(GENDERS)] for i in range(n)],
        "timestamp": ["2024-01-01 00:00:00"] * n,
    })


# ─── load_to_csv ─────────────────────────────────────────────────────────────

class TestLoadToCsv:
    def test_creates_csv_file(self, tmp_path):
        df = make_df(3)
        filepath = str(tmp_path / "out.csv")
        result = load_to_csv(df, filepath)
        assert os.path.exists(filepath)
        assert result == os.path.abspath(filepath)

    def test_csv_has_correct_row_count(self, tmp_path):
        df = make_df(5)
        filepath = str(tmp_path / "out.csv")
        load_to_csv(df, filepath)
        loaded = pd.read_csv(filepath)
        assert len(loaded) == 5

    def test_csv_has_correct_columns(self, tmp_path):
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        load_to_csv(df, filepath)
        loaded = pd.read_csv(filepath)
        assert list(loaded.columns) == list(df.columns)

    def test_raises_on_empty_df(self, tmp_path):
        filepath = str(tmp_path / "out.csv")
        with pytest.raises(ValueError, match="empty"):
            load_to_csv(pd.DataFrame(), filepath)

    def test_raises_on_none(self, tmp_path):
        filepath = str(tmp_path / "out.csv")
        with pytest.raises((ValueError, AttributeError)):
            load_to_csv(None, filepath)

    def test_raises_on_invalid_path(self):
        df = make_df(2)
        with pytest.raises((IOError, OSError)):
            load_to_csv(df, "/nonexistent_dir/subdir/out.csv")

    def test_single_row_csv(self, tmp_path):
        df = make_df(1)
        filepath = str(tmp_path / "single.csv")
        load_to_csv(df, filepath)
        loaded = pd.read_csv(filepath)
        assert len(loaded) == 1


# ─── load_to_google_sheets ───────────────────────────────────────────────────

class TestLoadToGoogleSheets:
    def test_raises_on_empty_df(self, tmp_path):
        cred_file = str(tmp_path / "creds.json")
        with open(cred_file, "w") as f:
            f.write("{}")
        with pytest.raises(ValueError, match="empty"):
            load_to_google_sheets(pd.DataFrame(), credentials_file=cred_file)

    def test_raises_on_missing_credentials(self):
        df = make_df(2)
        with pytest.raises(FileNotFoundError):
            load_to_google_sheets(df, credentials_file="nonexistent_creds.json")

    @patch("utils.load.Credentials")
    @patch("utils.load.gspread")
    def test_saves_to_existing_spreadsheet(self, mock_gspread, mock_creds_cls, tmp_path):
        cred_file = str(tmp_path / "creds.json")
        with open(cred_file, "w") as f:
            f.write('{"type": "service_account"}')

        mock_creds_cls.from_service_account_file.return_value = MagicMock()
        mock_client = MagicMock()
        mock_gspread.authorize.return_value = mock_client

        mock_spreadsheet = MagicMock()
        mock_spreadsheet.url = "https://docs.google.com/spreadsheets/d/fake"
        mock_worksheet = MagicMock()
        mock_client.open.return_value = mock_spreadsheet
        mock_spreadsheet.worksheet.return_value = mock_worksheet

        df = make_df(3)
        url = load_to_google_sheets(df, credentials_file=cred_file)
        assert "docs.google.com" in url
        mock_worksheet.update.assert_called_once()

    @patch("utils.load.Credentials")
    @patch("utils.load.gspread")
    def test_creates_new_spreadsheet_if_not_found(self, mock_gspread, mock_creds_cls, tmp_path):
        import gspread as gs_lib
        cred_file = str(tmp_path / "creds.json")
        with open(cred_file, "w") as f:
            f.write('{"type": "service_account"}')

        mock_creds_cls.from_service_account_file.return_value = MagicMock()
        mock_client = MagicMock()
        mock_gspread.authorize.return_value = mock_client
        mock_gspread.SpreadsheetNotFound = gs_lib.SpreadsheetNotFound

        mock_client.open.side_effect = gs_lib.SpreadsheetNotFound("not found")

        mock_spreadsheet = MagicMock()
        mock_spreadsheet.url = "https://docs.google.com/spreadsheets/d/new"
        mock_worksheet = MagicMock()
        mock_client.create.return_value = mock_spreadsheet
        mock_spreadsheet.worksheet.return_value = mock_worksheet

        df = make_df(2)
        url = load_to_google_sheets(df, credentials_file=cred_file)
        mock_client.create.assert_called_once()
        assert "docs.google.com" in url

    @patch("utils.load.Credentials")
    @patch("utils.load.gspread")
    def test_creates_new_worksheet_if_not_found(self, mock_gspread, mock_creds_cls, tmp_path):
        import gspread as gs_lib
        cred_file = str(tmp_path / "creds.json")
        with open(cred_file, "w") as f:
            f.write('{"type": "service_account"}')

        mock_creds_cls.from_service_account_file.return_value = MagicMock()
        mock_client = MagicMock()
        mock_gspread.authorize.return_value = mock_client
        mock_gspread.SpreadsheetNotFound = gs_lib.SpreadsheetNotFound
        mock_gspread.WorksheetNotFound = gs_lib.WorksheetNotFound

        mock_spreadsheet = MagicMock()
        mock_spreadsheet.url = "https://docs.google.com/spreadsheets/d/ws_test"
        mock_spreadsheet.worksheet.side_effect = gs_lib.WorksheetNotFound("not found")
        mock_worksheet = MagicMock()
        mock_spreadsheet.add_worksheet.return_value = mock_worksheet
        mock_client.open.return_value = mock_spreadsheet

        df = make_df(2)
        url = load_to_google_sheets(df, credentials_file=cred_file)
        mock_spreadsheet.add_worksheet.assert_called_once()
        assert "docs.google.com" in url


# ─── load_to_postgresql ──────────────────────────────────────────────────────

class TestLoadToPostgresql:
    def test_raises_on_empty_df(self):
        with pytest.raises(ValueError, match="empty"):
            load_to_postgresql(pd.DataFrame())

    def test_raises_on_missing_db_config(self):
        df = make_df(2)
        with pytest.raises(ValueError, match="db_config"):
            load_to_postgresql(df, db_config=None)

    def test_raises_on_incomplete_db_config(self):
        df = make_df(2)
        with pytest.raises(ValueError, match="missing keys"):
            load_to_postgresql(df, db_config={"host": "localhost"})

    @patch("utils.load.create_engine")
    def test_saves_data_successfully(self, mock_create_engine):
        mock_engine = MagicMock()
        mock_create_engine.return_value = mock_engine

        df = make_df(4)
        db_config = {
            "host": "localhost",
            "port": 5432,
            "database": "test_db",
            "user": "user",
            "password": "pass",
        }

        with patch.object(pd.DataFrame, "to_sql"):
            result = load_to_postgresql(df, db_config=db_config)
        assert result == 4

    @patch("utils.load.create_engine")
    def test_raises_runtime_on_db_error(self, mock_create_engine):
        mock_create_engine.side_effect = Exception("DB connection failed")

        df = make_df(2)
        db_config = {
            "host": "localhost",
            "port": 5432,
            "database": "db",
            "user": "u",
            "password": "p",
        }
        with pytest.raises(RuntimeError, match="Failed to save to PostgreSQL"):
            load_to_postgresql(df, db_config=db_config)

    @patch("utils.load.create_engine")
    def test_returns_correct_row_count(self, mock_create_engine):
        mock_engine = MagicMock()
        mock_create_engine.return_value = mock_engine
        df = make_df(7)
        db_config = {
            "host": "localhost", "port": 5432,
            "database": "db", "user": "u", "password": "p",
        }
        with patch.object(pd.DataFrame, "to_sql"):
            result = load_to_postgresql(df, db_config=db_config)
        assert result == 7


# ─── load (main) ─────────────────────────────────────────────────────────────

class TestLoad:
    def test_raises_on_empty_df(self, tmp_path):
        with pytest.raises(ValueError, match="empty"):
            load(pd.DataFrame(), csv_path=str(tmp_path / "out.csv"))

    def test_csv_saved_by_default(self, tmp_path):
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        results = load(df, csv_path=filepath)
        assert results["csv"]["status"] == "success"
        assert os.path.exists(filepath)

    def test_google_sheets_not_called_when_disabled(self, tmp_path):
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        results = load(df, csv_path=filepath, use_google_sheets=False)
        assert "google_sheets" not in results

    def test_postgresql_not_called_when_disabled(self, tmp_path):
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        results = load(df, csv_path=filepath, use_postgresql=False)
        assert "postgresql" not in results

    def test_csv_failure_recorded_in_results(self):
        df = make_df(2)
        results = load(df, csv_path="/nonexistent_dir/out.csv")
        assert results["csv"]["status"] == "failed"

    def test_google_sheets_failure_recorded(self, tmp_path):
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        results = load(
            df,
            csv_path=filepath,
            use_google_sheets=True,
            google_sheets_credentials="nonexistent.json",
        )
        assert results["google_sheets"]["status"] == "failed"

    def test_postgresql_failure_recorded(self, tmp_path):
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        results = load(
            df,
            csv_path=filepath,
            use_postgresql=True,
            db_config={
                "host": "localhost",
                "port": 5432,
                "database": "db",
                "user": "u",
                "password": "p",
            },
        )
        assert results["postgresql"]["status"] == "failed"

    @patch("utils.load.load_to_google_sheets")
    def test_google_sheets_called_when_enabled(self, mock_gsheets, tmp_path):
        mock_gsheets.return_value = "https://docs.google.com/fake"
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        results = load(
            df,
            csv_path=filepath,
            use_google_sheets=True,
            google_sheets_credentials="any.json",
        )
        mock_gsheets.assert_called_once()
        assert results["google_sheets"]["status"] == "success"

    @patch("utils.load.load_to_postgresql")
    def test_postgresql_called_when_enabled(self, mock_pg, tmp_path):
        mock_pg.return_value = 2
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        results = load(
            df,
            csv_path=filepath,
            use_postgresql=True,
            db_config={
                "host": "localhost",
                "port": 5432,
                "database": "db",
                "user": "u",
                "password": "p",
            },
        )
        mock_pg.assert_called_once()
        assert results["postgresql"]["status"] == "success"

    def test_results_dict_has_csv_key(self, tmp_path):
        df = make_df(2)
        filepath = str(tmp_path / "out.csv")
        results = load(df, csv_path=filepath)
        assert "csv" in results

    @patch("utils.load.load_to_google_sheets")
    @patch("utils.load.load_to_postgresql")
    def test_all_three_destinations(self, mock_pg, mock_gs, tmp_path):
        mock_gs.return_value = "https://docs.google.com/sheet"
        mock_pg.return_value = 3
        df = make_df(3)
        filepath = str(tmp_path / "out.csv")
        results = load(
            df,
            csv_path=filepath,
            use_google_sheets=True,
            use_postgresql=True,
            db_config={
                "host": "localhost", "port": 5432,
                "database": "db", "user": "u", "password": "p",
            },
        )
        assert results["csv"]["status"] == "success"
        assert results["google_sheets"]["status"] == "success"
        assert results["postgresql"]["status"] == "success"
