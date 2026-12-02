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

