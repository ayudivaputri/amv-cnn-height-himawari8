# AMV height assignment with CALIPSO-trained cloud-top heights (Himawari-8)

Processing code for the manuscript *"Atmospheric Motion Vector Height Assignment Using CALIPSO-Trained Cloud-Top Heights from Himawari-8"* (submitted to an AGU journal).

## Overview

Atmospheric motion vectors (AMVs) are tracked on daytime Himawari-8 AHI images in three channels: B03 (visible), B08 (water vapor), and B13 (infrared window). Each vector gets its height from a convolutional neural network (CNN) that estimates cloud-top height. The CNN is trained on CALIPSO CALIOP lidar cloud tops. The resulting AMVs are validated against radiosondes and ERA5 and compared with the operational JMA AMVs at equal yield.

All AMV settings are chosen on two independent periods in 2021 (1–7 July and 13–19 September) and then frozen. These settings are the template size, the height rule, the B08 filters, and the cloud-top-to-AMV-level offset (dz). The two test cases, the Baiu front (28 June–8 July 2018) and Typhoon Nanmadol (13–20 September 2022), are never used for tuning.

A gradient-boosting model (LightGBM; Ke et al., 2017) serves two support roles described in Section 3.2 of the manuscript. It gives the first-guess level for the tracking search, and its classifier version gives the cloud mask that selects the template pixels. The AMV heights themselves always come from the CNN.

## Repository layout

```
scripts/          processing steps (numbered in manuscript order), shared modules, Slurm job files
environment.yml   conda environment
LICENSE           MIT license
```

## Requirements

```bash
conda env create -f environment.yml
conda activate amv-cnn
```

`02_extract_prepbufr_cases.py` and `03_extract_prepbufr_2021.py` read PREPBUFR files with `py-ncepbufr`. That package needs its own environment (see the comment at the end of `environment.yml`).

## Data layout

Set two environment variables before running any step:

```bash
export AMV_ROOT=/path/to/project      # inputs (DATA/) and outputs (TEST1/)
export AMV_SCRATCH=/path/to/scratch   # large intermediate files
```

The scripts expect this layout:

```
$AMV_ROOT/DATA/AMV_PREPBUFR/<case>/                 NCEP PREPBUFR (JMA AMVs and radiosondes)
$AMV_ROOT/DATA/Himawari/Himawari_<case>_day/        Himawari-8 AHI, P-Tree 0.02° NetCDF (test cases)
$AMV_ROOT/DATA/Himawari/Himawari_train_day_calipso/ Himawari-8 AHI at CALIPSO overpasses (training)
$AMV_ROOT/DATA/CALIPSO/01kmCLay_V5/<year>/          CALIPSO CAL_LID_L2_01kmCLay-Standard-V5-00
$AMV_ROOT/DATA/MERRA2/<case or period>/M2I3NPASM/   MERRA-2 inst3_3d_asm_Np
$AMV_ROOT/TEST1/output/                             outputs (intermediate/, tables/, models/, paper/)
$AMV_SCRATCH/tuning2021/                            2021 PREPBUFR and Himawari-8 files
$AMV_SCRATCH/ERA5/cases/                            ERA5 pressure-level files of the test cases
$AMV_SCRATCH/ML_day/                                CALIPSO-Himawari-8 training samples
```

## Processing steps

The scripts are numbered in the order of the manuscript and are run in that order. Every script contributes to a result, figure, or table in the manuscript.

### Section 2: Data

| Script | What it does |
|---|---|
| `01_convert_hsd_2021.py` | Converts the 2021 Himawari-8 HSD files (NOAA archive on AWS) to the same 0.02° grid as the test cases |
| `02_extract_prepbufr_cases.py` | Extracts the JMA AMVs and JMA radiosonde winds from PREPBUFR for the test cases |
| `03_extract_prepbufr_2021.py` | Extracts the same data for the 2021 tuning periods |

### Section 3.1: CALIPSO-trained CNN for cloud-top height

| Script | What it does | Figure |
|---|---|---|
| `04_collocate_calipso.py` | Collocates CALIPSO cloud tops with Himawari-8 pixels, with parallax correction and a 5-min time window | 3 |
| `05_train_cnn.py` | Trains the CNN on 15 × 15-pixel patches of the 16 AHI bands with the Huber loss and AdamW | 4 |

### Sections 3.2 and 3.3: AMV tracking, height assignment, and tuning on 2021

| Script | What it does | Figure |
|---|---|---|
| `06_train_lightgbm.py` | Trains the gradient-boosting model that gives the first-guess level for the tracking search | 5 |
| `07_amv_tuning_2021.py` | Tracks AMVs in the 2021 tuning periods and assigns CNN heights | |
| `08_tune_select.py` | Chooses the template size, height rule, and dz on 2021, then tracks the test cases with the frozen settings | |
| `09_tune_midlevel.py` | Chooses the B08 filters on 2021 and builds the final AMV sets with QI and channel rules | |

### Section 4: Results

| Script | What it does | Section | Figure |
|---|---|---|---|
| `10_export_validation_data.py` | Exports the CNN predictions at the CALIPSO validation pixels, the equal-yield vectors, and the station list | 4.1, 4.3 | 2, 10 |
| `11_export_intro_data.py` | Exports the CALIPSO validation pixels with their B13 data and the example AMVs | 1, 4.1 | 1 |
| `12_cloudtop_vs_calipso.py` | Computes the IRW cloud-top height at the CALIPSO validation pixels for the comparison with the CNN | 4.1 | 6, 7 |
| `13_height_ablation.py` | Assigns IRW, CNN, and JMA heights to the same vectors and scores them against radiosondes | 4.2 | 8, 9 |
| `14_omb_era5.py` | Computes observation-minus-background (O−B) statistics against ERA5 for the CNN and JMA AMVs | 4.4 | 11 |
| `15_radiosonde_metrics.py` | Computes the radiosonde scores at equal yield (RMSVD, MVD, speed bias, height error), plus the ERA5 summary | 4.3 | |
| `16_consecutive_images.py` | Produces CNN AMVs for consecutive 10-min images on 19 September 2022 | 4.4 | 12 |

`15_radiosonde_metrics.py` reads the output of `14_omb_era5.py`, so `14` runs before `15`.

`13_height_ablation.py` also computes LightGBM heights and a second CNN template rule (median of the coldest 25% of cloudy pixels). A vector enters the identical-vector sample only when every one of these heights exists, so these extra heights define the sample of Section 4.2 even though the manuscript reports only IRW, CNN, and JMA.

### Figure data

| Script | What it does | Figure |
|---|---|---|
| `17_calipso_curtain.py` | Extracts a CALIPSO 532-nm attenuated-backscatter curtain | 1, 3 |
| `18_export_method_data.py` | Exports image crops and the CNN height map of the example AMV near Wajima | 4 |
| `19_export_tracking_data.py` | Exports the template, search area, and correlation surface of the tracking example | 5 |

`17_calipso_curtain.py` takes its input file and latitude range as arguments: `python 17_calipso_curtain.py <l1b.hdf> <out.npz> <lat_min> <lat_max>`.

## Shared modules

The modules below are not run on their own. The numbered steps import them.

| Module | Provides |
|---|---|
| `config.py` | Paths, case domains, periods, and collocation and tracking constants |
| `hsd_to_ptree.py` | Reads Himawari-8 HSD segments and regrids them (used by `01_convert_hsd_2021.py`) |
| `himawari_image.py` | Reads one Himawari-8 image for tracking |
| `tracking.py` | Normalized cross-correlation tracking with the MERRA-2 first guess, and template heights |
| `cnn_inference.py` | CNN cloud-top height on full images, and CNN template heights |
| `cloud_mask.py` | Gradient-boosting cloud mask (cloud probability of at least 0.5) for the template pixels |
| `height_tools.py` | Model inputs of an image, and height-to-pressure conversion with MERRA-2 |
| `channel_rules.py` | JMA channel rules (B03 at 700 hPa or more, B08 above 700 hPa, B13 at all levels) |
| `quality_index.py` | Quality index (QI) after Holmlund (1998) |
| `irw_height.py` | Infrared-window (IRW) height, and AMV–radiosonde collocation and scoring |
| `bestfit.py` | Distance to radiosonde stations, and the best-fit pressure of an AMV |

## Running on a cluster

The `.sbatch` files are Slurm jobs for the steps that need many CPU cores. Before you submit them from `scripts/`, change the partition, QOS, and conda environment to match your cluster. Logs are written to `scripts/logs/`, so create that folder first (`mkdir scripts/logs`).

## Data sources

The input data are not included in this repository.

- Himawari-8 AHI (test cases): JAXA Himawari Monitor P-Tree System, https://www.eorc.jaxa.jp/ptree/
- Himawari-8 AHI (2021 tuning periods): NOAA Himawari archive on Amazon Web Services
- CALIPSO CALIOP Level-2 1-km cloud layer, V5-00: NASA Langley Atmospheric Science Data Center
- MERRA-2 `inst3_3d_asm_Np`: NASA GES DISC, https://doi.org/10.5067/QBZ6MG944HW0
- ERA5 pressure levels: Copernicus Climate Data Store, https://doi.org/10.24381/cds.bd0915c6
- JMA AMVs and radiosondes: NCEP ADP global upper air observations (PREPBUFR), https://doi.org/10.5065/Z83F-N512

## License

MIT. See `LICENSE`.
