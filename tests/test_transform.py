import pytest
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.transform import (
    clean_price,
    clean_rating,
    clean_colors,
    clean_size,
    clean_gender,
    remove_invalid_titles,
    transform,
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def make_valid_df(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "Title": [f"Product {i}" for i in range(n)],
        "Price": [f"${10 + i}.99" for i in range(n)],
        "Rating": [f"{3.0 + i * 0.5} / 5" for i in range(n)],
        "Colors": [f"{i + 1} Colors" for i in range(n)],
        "Size": [f"Size: {'M' if i % 2 == 0 else 'L'}" for i in range(n)],
        "Gender": [f"Gender: {'Men' if i % 2 == 0 else 'Women'}" for i in range(n)],
        "timestamp": ["2024-01-01 00:00:00"] * n,
    })


# ─── clean_price ─────────────────────────────────────────────────────────────

class TestCleanPrice:
    def test_basic_conversion(self):
        assert clean_price("$29.99") == pytest.approx(29.99 * 16000)

    def test_no_dollar_sign(self):
        assert clean_price("29.99") == pytest.approx(29.99 * 16000)

    def test_price_with_comma(self):
        assert clean_price("$1,200.00") == pytest.approx(1200.0 * 16000)

    def test_none_returns_none(self):
        assert clean_price(None) is None

    def test_nan_returns_none(self):
        assert clean_price(float("nan")) is None

    def test_invalid_string_returns_none(self):
        assert clean_price("N/A") is None

    def test_empty_string_returns_none(self):
        assert clean_price("") is None

    def test_zero_price(self):
        assert clean_price("$0.00") == 0.0


# ─── clean_rating ─────────────────────────────────────────────────────────────

class TestCleanRating:
    def test_slash_format(self):
        assert clean_rating("4.5 / 5") == 4.5

    def test_plain_float(self):
        assert clean_rating("3.8") == 3.8

    def test_integer_rating(self):
        assert clean_rating("4") == 4.0

    def test_none_returns_none(self):
        assert clean_rating(None) is None

    def test_nan_returns_none(self):
        assert clean_rating(float("nan")) is None

    def test_invalid_string_returns_none(self):
        assert clean_rating("Invalid Rating") is None

    def test_out_of_range_returns_none(self):
        assert clean_rating("6.0") is None

    def test_zero_rating(self):
        assert clean_rating("0.0") == 0.0

    def test_rating_with_label(self):
        result = clean_rating("Rating: 4.2")
        assert result == 4.2


# ─── clean_colors ─────────────────────────────────────────────────────────────

class TestCleanColors:
    def test_standard_format(self):
        assert clean_colors("3 Colors") == 3

    def test_single_color(self):
        assert clean_colors("1 Color") == 1

    def test_no_text(self):
        assert clean_colors("5") == 5

    def test_none_returns_none(self):
        assert clean_colors(None) is None

    def test_nan_returns_none(self):
        assert clean_colors(float("nan")) is None

    def test_no_number_returns_none(self):
        assert clean_colors("Colors") is None


# ─── clean_size ──────────────────────────────────────────────────────────────

class TestCleanSize:
    def test_removes_prefix(self):
        assert clean_size("Size: M") == "M"

    def test_case_insensitive(self):
        assert clean_size("SIZE: XL") == "XL"

    def test_no_prefix(self):
        assert clean_size("L") == "L"

    def test_none_returns_none(self):
        assert clean_size(None) is None

    def test_nan_returns_none(self):
        assert clean_size(float("nan")) is None

    def test_empty_after_strip_returns_none(self):
        assert clean_size("Size: ") is None


# ─── clean_gender ─────────────────────────────────────────────────────────────

class TestCleanGender:
    def test_removes_prefix(self):
        assert clean_gender("Gender: Men") == "Men"

    def test_case_insensitive(self):
        assert clean_gender("GENDER: Women") == "Women"

    def test_no_prefix(self):
        assert clean_gender("Unisex") == "Unisex"

    def test_none_returns_none(self):
        assert clean_gender(None) is None

    def test_nan_returns_none(self):
        assert clean_gender(float("nan")) is None

    def test_empty_after_strip_returns_none(self):
        assert clean_gender("Gender: ") is None


# ─── remove_invalid_titles ────────────────────────────────────────────────────

class TestRemoveInvalidTitles:
    def test_removes_unknown_product(self):
        df = pd.DataFrame({"Title": ["Valid Product", "Unknown Product", "Another Product"]})
        result = remove_invalid_titles(df)
        assert len(result) == 2
        assert "Unknown Product" not in result["Title"].values

    def test_case_insensitive_removal(self):
        df = pd.DataFrame({"Title": ["unknown product", "Good Jacket"]})
        result = remove_invalid_titles(df)
        assert len(result) == 1
        assert result["Title"].iloc[0] == "Good Jacket"

    def test_raises_if_no_title_column(self):
        df = pd.DataFrame({"Name": ["A", "B"]})
        with pytest.raises(KeyError):
            remove_invalid_titles(df)

    def test_no_removal_when_all_valid(self):
        df = pd.DataFrame({"Title": ["Shirt", "Pants", "Jacket"]})
        result = remove_invalid_titles(df)
        assert len(result) == 3

    def test_handles_null_titles(self):
        df = pd.DataFrame({"Title": ["Good", None, "Unknown Product"]})
        result = remove_invalid_titles(df)
        assert len(result) == 1


# ─── transform ───────────────────────────────────────────────────────────────

class TestTransform:
    def test_returns_dataframe(self):
        df = make_valid_df(3)
        result = transform(df)
        assert isinstance(result, pd.DataFrame)

    def test_price_converted_to_rupiah(self):
        df = make_valid_df(1)
        result = transform(df)
        assert result["Price"].iloc[0] == pytest.approx(10.99 * 16000)

    def test_rating_is_float(self):
        df = make_valid_df(1)
        result = transform(df)
        assert result["Rating"].dtype == float

    def test_colors_is_int(self):
        df = make_valid_df(1)
        result = transform(df)
        assert result["Colors"].dtype in [int, "int64", "int32"]

    def test_size_no_prefix(self):
        df = make_valid_df(1)
        result = transform(df)
        assert "Size:" not in result["Size"].iloc[0]

    def test_gender_no_prefix(self):
        df = make_valid_df(1)
        result = transform(df)
        assert "Gender:" not in result["Gender"].iloc[0]

    def test_no_nulls_in_output(self):
        df = make_valid_df(3)
        df.loc[1, "Price"] = None  # introduce null
        result = transform(df)
        assert result.isnull().sum().sum() == 0

    def test_no_duplicates_in_output(self):
        df = make_valid_df(2)
        df = pd.concat([df, df], ignore_index=True)  # duplicate all rows
        result = transform(df)
        assert result.duplicated().sum() == 0

    def test_removes_unknown_product_rows(self):
        df = make_valid_df(2)
        df.loc[0, "Title"] = "Unknown Product"
        result = transform(df)
        assert "Unknown Product" not in result["Title"].values

    def test_raises_on_empty_dataframe(self):
        with pytest.raises(ValueError, match="empty"):
            transform(pd.DataFrame())

    def test_raises_on_none(self):
        with pytest.raises((ValueError, AttributeError)):
            transform(None)

    def test_raises_on_missing_columns(self):
        df = pd.DataFrame({"Title": ["A"], "Price": ["$10"]})
        with pytest.raises(KeyError):
            transform(df)

    def test_timestamp_column_preserved(self):
        df = make_valid_df(2)
        result = transform(df)
        assert "timestamp" in result.columns

    def test_index_reset(self):
        df = make_valid_df(3)
        result = transform(df)
        assert list(result.index) == list(range(len(result)))

    def test_invalid_price_rows_dropped(self):
        df = make_valid_df(3)
        df.loc[1, "Price"] = "not-a-price"
        result = transform(df)
        # Row 1 should be dropped (price → None → dropped)
        assert len(result) == 2

    def test_invalid_rating_rows_dropped(self):
        df = make_valid_df(3)
        df.loc[0, "Rating"] = "Invalid Rating"
        result = transform(df)
        assert len(result) == 2
