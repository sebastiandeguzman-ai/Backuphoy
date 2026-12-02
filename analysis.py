
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)

import os
OUT_DIR = os.path.join("outputs", "tables")
os.makedirs(OUT_DIR, exist_ok=True)

def save_table(df, filename):
    path = os.path.join(OUT_DIR, filename)
    df.to_csv(path, index=False)
    print(f"[saved] {path} ({len(df)} rows)")

flemms = pd.read_excel("data/FLEMMS_2008-2024_integrated.xlsx", sheet_name="stacked_long")
region_crosswalk = pd.read_excel("data/FLEMMS_2008-2024_integrated.xlsx", sheet_name="region_crosswalk")

YEARS = [2008, 2013, 2019, 2024]
EXPECTED_N = {2008: 18, 2013: 17, 2019: 18, 2024: 18}
ROLE = {"FUNC_RWCC": "primary", "BASIC_RW": "reference", "FUNC_RWC": "bridge"}

reg = flemms[
    (flemms["geography_code"] != "PH")
    & (flemms["area"] == "All")
    & (flemms["age_group"] == "All")
    & (flemms["sex"] == "Both")
    & (flemms["indicator"].isin(ROLE))
]
all_regions = sorted(reg["geography_code"].unique())

audit = []
for ind in ROLE:
    for yr in YEARS:
        sub = reg[(reg["indicator"] == ind) & (reg["year"] == yr)]
        nan_codes = sorted(sub.loc[sub["rate"].isna(), "geography_code"])
        absent = sorted(set(all_regions) - set(sub["geography_code"]))
        n_valid = sub["rate"].notna().sum()
        audit.append({
            "indicator": ind, "year": yr,
            "n_rows": len(sub), "n_valid": n_valid,
            "expected": EXPECTED_N[yr], "diff": n_valid - EXPECTED_N[yr],
            "rate_is_NaN": ", ".join(nan_codes) or "-",
            "row_absent": ", ".join(absent) or "-",
            "dup_rows": len(sub) - sub["geography_code"].nunique(),
        })

audit = pd.DataFrame(audit)
print(audit.to_string(index=False))

def iqr(x):
    return x.quantile(0.75) - x.quantile(0.25)

stats = (
    reg.dropna(subset=["rate"])
    .groupby(["indicator", "year"])["rate"]
    .agg(count="count", mean="mean", median="median", std="std",
         min="min", max="max", iqr=iqr)
)
full_idx = pd.MultiIndex.from_product([list(ROLE), YEARS], names=["indicator", "year"])
stats = stats.reindex(full_idx)                     
stats["count"] = stats["count"].fillna(0).astype(int)
stats.insert(0, "role", stats.index.get_level_values("indicator").map(ROLE))
stats["note"] = np.where(stats["count"] == 0, "NO DATA for this indicator-year", "")
print(stats.round(2).to_string())

# OUTPUT: summary_stats_by_year.csv  (owner: Venice Anne Cartera)
save_table(stats.reset_index(), "summary_stats_by_year.csv")

prim, brg = stats.loc["FUNC_RWCC"], stats.loc["FUNC_RWC"]
gap_years = prim.index[prim["count"] == 0]
combined = pd.concat([prim.drop(index=gap_years), brg.loc[gap_years]]).sort_index()
combined["series_used"] = np.where(combined.index.isin(gap_years),
                                   "FUNC_RWC (bridge, not FUNC_RWCC)", "FUNC_RWCC")
print(combined.round(2).to_string())

geos = sorted(flemms["geography_code"].unique())
sexes = sorted(flemms["sex"].unique())
ages = sorted(flemms["age_group"].unique())
KEY = ["geography_code", "sex", "age_group", "year"]

def coverage_table(df, indicator, area="All"):
    d = df[(df["indicator"] == indicator) & (df["area"] == area)]
    status = (
        d.groupby(KEY)["rate"]
        .agg(lambda x: "ok" if x.notna().any() else "NaN")   
    )
    full = pd.MultiIndex.from_product([geos, sexes, ages, YEARS], names=KEY)
    status = status.reindex(full).fillna("absent")          
    return status.unstack("year")

coverage = {ind: coverage_table(flemms, ind) for ind in ROLE | {"BASIC_RW_10_64": None}}
for ind, tbl in coverage.items():
    print(f"\n=== Coverage: {ind} (ok / NaN / absent) ===")
    # show only combinations that exist in at least one year (drops all-"absent" rows)
    print(tbl[(tbl != "absent").any(axis=1)].to_string())

# OUTPUT: coverage_matrix.csv  (owner: Venice Anne Cartera)
# One row per indicator x geography x sex x age_group that exists in at least one year;
# status_<year> is ok / NaN / absent.
coverage_matrix = pd.concat(
    {ind: tbl[(tbl != "absent").any(axis=1)] for ind, tbl in coverage.items()},
    names=["indicator"],
).reset_index()
coverage_matrix.columns = [f"status_{c}" if isinstance(c, (int, np.integer)) else c
                           for c in coverage_matrix.columns]
save_table(coverage_matrix, "coverage_matrix.csv")

valid = flemms.dropna(subset=["rate"])
non_all_geos = sorted(valid.loc[valid["age_group"] != "All", "geography_code"].unique())
r08_2013 = flemms[(flemms["geography_code"] == "R08") & (flemms["year"] == 2013)]

print(non_all_geos)
print(r08_2013)

print("""
NOTES
- Age-group detail (age_group != "All") exists only for PH in this file
  (147/144/75/75 rows in 2008/2013/2019/2024). The workbook does not state
  why; regional rows are all age_group == "All".
- R08 (Eastern Visayas) has no 2013 rows: PSA excluded Region VIII from the
  2013 PUF because of Typhoon Yolanda (see README and unmatched_summary).
  The empty R08/2013 frame is expected, not a pipeline bug.
""")

NAT_IND = ["FUNC_RWCC", "FUNC_RWC", "BASIC_RW", "BASIC_RW_10_64"]
nat = flemms[
    (flemms["geography_code"] == "PH")
    & (flemms["area"] == "All")
    & (flemms["age_group"] == "All")
    & (flemms["sex"] == "Both")
    & (flemms["indicator"].isin(NAT_IND))
]
assert not nat.duplicated(["indicator", "year"]).any(), "duplicate indicator-year rows"

cols = ["rate"] + (["age_base"] if "age_base" in nat.columns else [])
grid = pd.MultiIndex.from_product([NAT_IND, YEARS], names=["indicator", "year"])
nat_long = nat.set_index(["indicator", "year"])[cols].reindex(grid)

BASIC_RW_BASE = {2008: "6+", 2013: "10+",
                 2019: "5+", 2024: "5+"}

def flag(ind, yr, rate):
    f = []
    if ind == "BASIC_RW":
        f.append(f"age base {BASIC_RW_BASE[yr]}")
    if ind == "FUNC_RWCC" and yr == 2024:
        f.append("series reset (PSA Board Resolution No. 13)")
    if pd.isna(rate):
        f.append("no data")
    return "; ".join(f)

nat_long["flag"] = [flag(i, y, r) for (i, y), r in zip(nat_long.index, nat_long["rate"])]

print(nat_long["rate"].unstack("indicator")[NAT_IND].round(2).to_string())
print(nat_long["flag"].unstack("indicator")[NAT_IND].to_string())

if "age_base" in nat_long.columns:
    print(nat_long["age_base"].unstack("indicator")[NAT_IND].to_string())

# OUTPUT: national_series_2008_2024.csv  (owner: Venice Anne Cartera)
save_table(nat_long.reset_index(), "national_series_2008_2024.csv")


