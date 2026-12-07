# Shared configuration: paths, case domains and periods, radiosonde collocation, best-fit pressure and tracking settings.
import os
from pathlib import Path

# Project root holding DATA/ (inputs, read only) and TEST1/ (outputs). Set AMV_ROOT to your own location.
ROOT = Path(os.environ.get("AMV_ROOT", Path(__file__).resolve().parents[2]))
# Large intermediate files (training samples, tuning data, ERA5). Set AMV_SCRATCH to a scratch disk.
SCRATCH = Path(os.environ.get("AMV_SCRATCH", ROOT / "scratch"))
PREPBUFR = ROOT / "DATA" / "AMV_PREPBUFR"   # read only
TEST = ROOT / "TEST1"
INTER = TEST / "output" / "intermediate"
TABLES = TEST / "output" / "tables"

# Case domains follow Table 1 of the manuscript
CASES = {
    "Baiu2018": {"lat": (31.0, 37.0), "lon": (128.0, 137.0)},
    "Nanmadol2022": {"lat": (20.0, 42.0), "lon": (127.0, 145.0)},
}
CYCLES = ("00", "12")          # radiosonde hours; 00 UTC = day (09 JST), 12 UTC = night (21 JST)

JMA_SAID = 173                 # Himawari-8
JMA_TYP = {242: "IR/VIS low", 250: "WV", 252: "IR/VIS"}
RAOB_TYP = 220                 # rawinsonde wind
RAOB_SID_RANGE = (47400, 47999)  # JMA stations (block 47 below 47400 is Korea)
GOOD_QM = 3                    # PREPBUFR quality marker <= 3 is accepted

# AMV - radiosonde collocation criteria
MAX_DIST_KM = 150.0
MAX_DT_H = 1.5

# Best-fit pressure (following Velden & Bedka 2009; Salonen et al. 2015)
BF_P_TOP, BF_P_BOT, BF_DP = 100.0, 1000.0, 1.0   # search grid (hPa)
BF_MAX_GAP = 100.0             # do not interpolate between sonde levels more than 100 hPa apart
BF_MAX_VD = 4.0                # minimum vector difference must be < 4 m/s
BF_UNIQUE_DVD = 2.0            # outside +-100 hPa of the best fit, VD must exceed min + 2 m/s
BF_UNIQUE_DP = 100.0


# ---- AMV tracking (daytime) ----
HIMAWARI = ROOT / "DATA" / "Himawari"          # read only
DAY_DIRS = {"Baiu2018": HIMAWARI / "Himawari_Baiu2018_day",
            "Nanmadol2022": HIMAWARI / "Himawari_Nanmadol2022_day"}
CASE_DAYS = {"Baiu2018": ("2018-06-28", "2018-07-08"), "Nanmadol2022": ("2022-09-13", "2022-09-20")}
DAY_SLOTS = ["0010", "0020", "0030", "0040", "0050", "0100"]   # manuscript Table 1 (day)
# Channels used by JMA for Himawari-8 AMVs (Shimoji 2017): VIS B03, WV B08, IR B13
TRACK_CHANNELS = {"B13": "tbb_13", "B08": "tbb_08", "B03": "albedo_03"}
GRID_STEP_PX = 16       # one target per template (no overlap)
DT_S = 600.0            # full-disk repeat cycle
MIN_CORR = 0.8          # normalised cross-correlation threshold
MAX_CONSIST = 5.0       # forward vs backward vector difference (m/s); also <= 0.3 x speed
MIN_CONTRAST = {"tbb_13": 2.0, "tbb_08": 1.0, "albedo_03": 0.03}   # template std (K or albedo)
MAX_SZA_VIS = 70.0      # solar zenith limit for B03

# ---- Independent tuning periods (2021): every AMV parameter is chosen here, the cases are pure tests ----
# Tuning data (PREPBUFR, and Himawari-8 HSD converted by 01_convert_hsd_2021.py to the P-Tree layout on the
# Nanmadol day grid, which contains the Baiu domain) are stored under SCRATCH/tuning2021.
TUNE_ROOT = SCRATCH / "tuning2021"
TUNE_PREPBUFR = TUNE_ROOT / "prepbufr"
TUNE_HIMAWARI = TUNE_ROOT / "himawari"
TUNE_CASES = {
    "Tune2021Jul": {"lat": (20.0, 42.0), "lon": (128.0, 145.0)},   # Baiu season
    "Tune2021Sep": {"lat": (20.0, 42.0), "lon": (128.0, 145.0)},   # typhoon season
}
TUNE_DAYS = {"Tune2021Jul": ("2021-07-01", "2021-07-07"), "Tune2021Sep": ("2021-09-13", "2021-09-19")}


def merra2_file(case, d, product="M2I3NPASM", name="inst3_3d_asm_Np"):
    """MERRA-2 daily file of a case/period. Stream 400 normally; some months (e.g. Jun-Sep 2021) exist
    only as the reprocessed stream 401."""
    folder = ROOT / "DATA" / "MERRA2" / case / product
    for stream in ("400", "401"):
        f = folder / f"MERRA2_{stream}.{name}.{d:%Y%m%d}.nc4"
        if f.exists():
            return f
    return folder / f"MERRA2_400.{name}.{d:%Y%m%d}.nc4"
