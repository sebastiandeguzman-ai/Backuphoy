import logging
import re

import numpy as np
import pandas as pd
import pytest

from src.validator import (
    DomainValidationError,
    IntegrityValidationError,
    NIRHarmonizationError,
    SchemaValidationError,
    _make_valid_sample_df,
    validate_literacy_consistency,
    validate_nir_harmonization,
    validate_primary_keys,
    validate_schema,
    validate_value_domains,
    validate_wave_dataset,
)

@pytest.fixture
def valid_df():
    """Valid 3-row sample for survey year 2024."""
    return _make_valid_sample_df(2024)

# Normal case
def test_valid_sample_passes_all_checks(valid_df):
    validate_schema(valid_df)
    validate_primary_keys(valid_df, 2024)
    validate_value_domains(valid_df)
    assert validate_nir_harmonization(valid_df) == {"Negros Occidental": 1, "Negros Oriental": 1}
    assert validate_literacy_consistency(valid_df, strict=True) == []

#-errorss--
# SchemaValidationError
def test_schema_missing_column(valid_df):
    bad_df = valid_df.drop(columns=["is_nir"])
    with pytest.raises(SchemaValidationError, match=re.escape("Missing=['is_nir']")):
        validate_schema(bad_df)


    cols = list(valid_df.columns)
    cols[0], cols[1] = cols[1], cols[0]
    with pytest.raises(SchemaValidationError, match="OrderMatch=False"):
        validate_schema(valid_df[cols])

feat: add IntegrityValidationError tests for duplicates, wrong year, and empty data
def test_schema_wrong_column_order(valid_df):
