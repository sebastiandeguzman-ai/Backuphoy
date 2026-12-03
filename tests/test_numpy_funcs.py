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

# ----------------------------------------------------------------------------
# compute_numpy_vectorized_metrics  (hand-computed)
#   3 regions x 2 years x 3 sexes.  NOTE: sex_gap uses sex slots 1 and 2
#   (Male - Female), so the sex axis must have 3 entries; with only 2 the gap
#   array comes out empty. The function also looks up "R08" and 2013 by name.
# ----------------------------------------------------------------------------
REG3 = ["R01", "R08", "R09"]
YRS2 = [2008, 2013]

#                      Both  Male  Female
ARR = np.array([
    [[90, 92, 88], [85, 84, 86]],   
    [[80, 78, 82], [NAN, NAN, NAN]], 
    [[70, 70, 70], [60, 65, 55]], 
], dtype=float)


def test_hand_computed_ranks_diffs_and_gap():
    ranks, diff, gap = compute_numpy_vectorized_metrics(ARR, REG3, YRS2)

    assert ranks.shape == (3, 2, 3)
    assert diff.shape == (3, 1, 3)     
    assert gap.shape == (3, 2, 1)

    expected_ranks = np.array([
        [[1, 1, 1], [1, 1, 1]],
        [[2, 2, 2], [NAN, NAN, NAN]],
        [[3, 3, 3], [2, 2, 2]],
    ], dtype=float)
    np.testing.assert_array_equal(ranks, expected_ranks)

    expected_diff = np.array([
        [[-5, -8, -2]],
        [[NAN, NAN, NAN]],
        [[-10, -5, -15]],
    ], dtype=float)
    np.testing.assert_allclose(diff, expected_diff, equal_nan=True)

    expected_gap = np.array([
        [[4], [-2]],
        [[-4], [NAN]],
        [[0], [10]],
    ], dtype=float)
    np.testing.assert_allclose(gap, expected_gap, equal_nan=True)


def test_tied_ranks_use_competition_ranking():
    regions = ["R01", "R02", "R08", "R09"]
    one_year = np.array([90.0, 90.0, 80.0, 70.0])            # 2008
    two_year = np.array([50.0, 60.0, NAN, 60.0])             # 2013 (R08 missing)
    arr = np.stack([one_year, two_year], axis=1)[:, :, None].repeat(3, axis=2)

    ranks, _, _ = compute_numpy_vectorized_metrics(arr, regions, YRS2)

    # 2008: tie for 1st -> 1, 1, then next rank skips to 3, then 4
    np.testing.assert_array_equal(ranks[:, 0, 0], [1, 1, 3, 4])
    # 2013: R02 and R09 tie for 1st, R01 is 3rd, R08 stays NaN
    np.testing.assert_array_equal(ranks[:, 1, 0], [3, 1, NAN, 1])


def test_all_nan_year_gives_all_nan_ranks_without_crashing():
    arr = ARR.copy()
    arr[:, 1, :] = NAN                   
    ranks, diff, gap = compute_numpy_vectorized_metrics(arr, REG3, YRS2)

    assert np.isnan(ranks[:, 1, :]).all()
    assert not np.isnan(ranks[:, 0, :]).any()
    assert np.isnan(diff).all()     
    assert np.isnan(gap[:, 1, :]).all()


def test_entirely_nan_array():
    arr = np.full((3, 2, 3), NAN)
    ranks, diff, gap = compute_numpy_vectorized_metrics(arr, REG3, YRS2)
    assert np.isnan(ranks).all() and np.isnan(diff).all() and np.isnan(gap).all()


def test_single_year_has_no_interwave_diffs():
    arr = np.array([[[90, 92, 88]], [[80, 78, 82]], [[70, 70, 70]]], dtype=float)
    ranks, diff, gap = compute_numpy_vectorized_metrics(arr, REG3, [2013])

    assert diff.shape == (3, 0, 3)   
    assert gap.shape == (3, 1, 1)
    assert np.isnan(ranks[1, 0, :]).all()
    np.testing.assert_array_equal(ranks[[0, 2], 0, 0], [1, 3])


def test_requires_r08_and_2013_by_name():
    arr = ARR.copy()
    with pytest.raises(ValueError):
        compute_numpy_vectorized_metrics(arr, ["R01", "R02", "R09"], YRS2)
    with pytest.raises(ValueError):
        compute_numpy_vectorized_metrics(arr, REG3, [2008, 2019])


# ----------------------------------------------------------------------------
# verify_numpy_against_pandas
# ----------------------------------------------------------------------------
def _pipeline():
    rng = np.random.default_rng(0)
    lookup = {}

    def rate(i, yr, sx):
        if yr == 2013:
            return NAN
        key = (i, yr, sx)
        lookup.setdefault(key, round(float(rng.uniform(40, 90)), 1))
        return lookup[key]

    drop = {("NIR", 2008, s) for s in SEXES} | {("NIR", 2019, s) for s in SEXES}
    flemms = make_flemms(rate, drop=drop)
    arr, regions, years, sexes = build_func_rwcc_3d_array(flemms, make_crosswalk())
    ranks, diff, gap = compute_numpy_vectorized_metrics(arr, regions, years)
    return flemms, regions, years, sexes, ranks, diff, gap


def test_numpy_matches_pandas_on_fake_data(capsys):
    flemms, regions, years, sexes, ranks, diff, gap = _pipeline()
    verify_numpy_against_pandas(flemms, regions, years, sexes, ranks, diff, gap)  # no AssertionError


def test_verify_detects_a_corrupted_array():
    flemms, regions, years, sexes, ranks, diff, gap = _pipeline()

    bad_ranks = ranks.copy()
    bad_ranks[0, 0, 0] += 1
    with pytest.raises(AssertionError, match="ranks"):
        verify_numpy_against_pandas(flemms, regions, years, sexes, bad_ranks, diff, gap)

    bad_gap = gap.copy()
    bad_gap[0, 0, 0] += 1
    with pytest.raises(AssertionError, match="sex_gap"):
        verify_numpy_against_pandas(flemms, regions, years, sexes, ranks, diff, bad_gap)