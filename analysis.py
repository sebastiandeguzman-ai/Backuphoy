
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
