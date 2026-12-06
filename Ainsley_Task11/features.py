import numpy as np
import pandas as pd

NUM_COLS = [    "DataYear", "Latitude", "Longitude", "YearBuilt", "NumberofFloors", "NumberofBuildings",
    "PropertyGFATotal", "PropertyGFABuildings", "PropertyGFAParking",
    "SelfReportGFATotal", "SelfReportGFABuildings", "SelfReportParking",
    "LargestPropertyUseTypeGFA", "SecondLargestPropertyUseTypeGFA", "ThirdLargestPropertyUseTypeGFA",
]

CAT_COLS = [
    "BuildingType", "Neighborhood", "CouncilDistrictCode", "ZipCode", "EPAPropertyType",
    "LargestPropertyUseType", "SecondLargestPropertyUseType", "ThirdLargestPropertyUseType", "Demolished",
]

def load_raw(prefix):
   X = pd.read_csv(prefix + ".X", sep=r"\s+", header=None, names=NUM_COLS, na_values=["nan"])
   rows = []
   with open(prefix + ".txt", encoding="utf-8") as f:
      for line in f:
         rows.append(dict(kv.split("=", 1) for kv in line.rstrip("\n").split(" | ")))
   cats = pd.DataFrame(rows).reindex(columns=CAT_COLS)
   return pd.concat([X, cats], axis=1)
      
def load_target(prefix):
   return np.loadtxt(prefix + ".RT")

def clean_text(s):
   s =  s.fillna("").astype(str).str.strip().str.lower()
   s = s.str.replace(r"\s+", " ", regex=True)
   return s.replace("", "none")

def make_features(df):
   out = pd.DataFrame(index=df.index)
   for c in NUM_COLS:
      out[c] = df[c]

   gfa = df["PropertyGFATotal"].fillna(df["SelfReportGFATotal"])
   gfa_bld = df["PropertyGFABuildings"].fillna(gfa)
   out["log_gfa"] = np.log1p(gfa.clip(lower=0))
   out["log_gfa_buildings"] = np.log1p(gfa_bld.clip(lower=0))
   out["log_largest_use_gfa"] = np.log1p(df["LargestPropertyUseTypeGFA"].clip(lower=0))
   out["parking_frac"] = df["PropertyGFAParking"] / gfa.replace(0, np.nan)
   out["age"] = df["DataYear"] - df["YearBuilt"]
   out["gfa_per_floor"] = gfa_bld / df["NumberofFloors"].replace(0, np.nan)
   for c in CAT_COLS:
      out[c] = clean_text(df[c])
   return out

FEATURE_NUM = NUM_COLS + ["log_gfa", "log_gfa_buildings", "log_largest_use_gfa",
                          "parking_frac", "age", "gfa_per_floor"]