import numpy as np
import pandas as pd
import pytest

from _loader import load_functions

ns = load_functions("numpy_metrics.py")
build_func_rwcc_3d_array = ns["build_func_rwcc_3d_array"]
compute_numpy_vectorized_metrics = ns["compute_numpy_vectorized_metrics"]
verify_numpy_against_pandas = ns["verify_numpy_against_pandas"]

NAN = np.nan
SEXES = ["Both", "Male", "Female"]
REGIONS_18 = [
    "NCR", "CAR", "R01", "R02", "R03", "R04A", "R04B", "R05", "R06",
    "R07", "R08", "R09", "R10", "R11", "R12", "R13", "ARMM", "NIR",
]
YEARS = [2008, 2013, 2019, 2024]


# ----------------------------------------------------------------------------
# helpers
def make_crosswalk(regions=REGIONS_18):
    return pd.DataFrame({"code": ["PH"] + list(regions)})


def make_flemms(rate_fn, regions=REGIONS_18, drop=()):
    """Fake stacked_long frame. rate_fn(region_idx, year, sex) -> rate (or NaN).
    `drop` is a set of (region, year, sex) rows to leave out entirely."""
    rows = []
    for i, reg in enumerate(regions):
        for yr in YEARS:
            for sx in SEXES:
                if (reg, yr, sx) in drop:
                    continue
                rows.append(dict(indicator="FUNC_RWCC", age_group="All", area="All",
                                 geography_code=reg, year=yr, sex=sx,
                                 rate=rate_fn(i, yr, sx)))
    rows += [
        dict(indicator="FUNC_RWCC", age_group="All", area="All", geography_code="PH",
             year=2008, sex="Both", rate=99.0),
        dict(indicator="BASIC_RW", age_group="All", area="All", geography_code="NCR",
             year=2008, sex="Both", rate=1.0),
        dict(indicator="FUNC_RWCC", age_group="10-14", area="All", geography_code="NCR",
             year=2008, sex="Both", rate=2.0),
        dict(indicator="FUNC_RWCC", age_group="All", area="Urban", geography_code="NCR",
             year=2008, sex="Both", rate=3.0),
    ]
    return pd.DataFrame(rows)


def varied_rate(i, yr, sx):
    if yr == 2013:
        return NAN
    return 50 + 2 * i + (yr - 2008) * 0.1 + SEXES.index(sx) * 0.3

# ----------------------------------------------------------------------------
# build_func_rwcc_3d_array
# ----------------------------------------------------------------------------
def test_build_shape_axes_and_cell_placement():
    flemms = make_flemms(varied_rate)
    arr, regions, years, sexes = build_func_rwcc_3d_array(flemms, make_crosswalk())

    assert arr.shape == (18, 4, 3)
    assert arr.dtype == np.float64
    assert regions == REGIONS_18 
    assert years == YEARS
    assert sexes == SEXES
    # a few cells land where the axes say they should
    assert arr[0, 0, 0] == varied_rate(0, 2008, "Both") 
    assert arr[17, 3, 2] == varied_rate(17, 2024, "Female") 
    assert arr[0, 0, 0] not in (99.0, 1.0, 2.0, 3.0)


def test_build_missing_rows_and_nan_rates_become_nan():
    drop = {("NIR", 2008, "Both"), ("NIR", 2008, "Male"), ("NIR", 2008, "Female")}
    flemms = make_flemms(varied_rate, drop=drop)
    arr, regions, years, _ = build_func_rwcc_3d_array(flemms, make_crosswalk())

    nir = regions.index("NIR")
    assert np.isnan(arr[nir, years.index(2008), :]).all()  
    assert np.isnan(arr[:, years.index(2013), :]).all()        
    assert np.isnan(arr).sum() == 18 * 3 + 3


def test_build_rejects_duplicate_keys():
    flemms = make_flemms(varied_rate)
    dup = flemms[(flemms["geography_code"] == "NCR") & (flemms["year"] == 2008)
                 & (flemms["sex"] == "Both") & (flemms["age_group"] == "All")
                 & (flemms["area"] == "All") & (flemms["indicator"] == "FUNC_RWCC")]
    flemms = pd.concat([flemms, dup], ignore_index=True)
    with pytest.raises(AssertionError, match="Duplicate"):
        build_func_rwcc_3d_array(flemms, make_crosswalk())


def test_build_rejects_wrong_region_count():
    regions = REGIONS_18[:5]
    flemms = make_flemms(varied_rate, regions=regions)
    with pytest.raises(AssertionError, match="Expected shape"):
        build_func_rwcc_3d_array(flemms, make_crosswalk(regions))