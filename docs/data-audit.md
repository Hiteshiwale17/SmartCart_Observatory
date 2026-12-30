# Data Audit — SmartCart Observatory

**Source:** Kaggle "Customer Personality Analysis" by Akash Patel  
**URL:** https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis  
**Licence:** CC0: Public Domain (credited in README and app footer)  
**Local file:** `data/raw/marketing_campaign.csv` (220,188 bytes)

## Format & Parsing Checks
| Check | Verified Result |
|---|---|
| Delimiter | Tab-separated (`\t`) |
| Rows × Columns | **2,240 × 29** |
| Domain Framing | Contains `NumStorePurchases`, `NumCatalogPurchases`, `NumWebPurchases` → **retail / omnichannel customer data** (not pure e-commerce) |
| Date Column (`Dt_Customer`) | Day-first (`DD-MM-YYYY`): `dayfirst=True` produces **0** `NaT` (`2012-07-30` to `2014-06-29`); `dayfirst=False` produces **1,324** `NaT` |
| Reference Date for Age/Tenure | `2014-06-29` (latest `Dt_Customer` in raw dataset; reference year = **2014**) |
| Exact Duplicates (including `ID`) | **0** |
| Exact Duplicates (excluding `ID`) | **182** rows share identical non-ID attributes (documented & deduplicated keeping first occurrence in cleaned modelling set; toggle/count tracked in cleaning report) |
| Missing Values | `Income`: **24** missing values (all other columns: 0 missing) |
| Constant Columns | `Z_CostContact` (all `3`), `Z_Revenue` (all `11`) — dropped |

## Optional Column Inventory
| Column Group | Columns | Status | Notes |
|---|---|---|---|
| Purchase counts | `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumWebVisitsMonth` | **Present** | Enables omnichannel frequency, web share, deal share |
| Past campaigns | `AcceptedCmp1`, `AcceptedCmp2`, `AcceptedCmp3`, `AcceptedCmp4`, `AcceptedCmp5` | **Present** | **Excluded from clustering.** Used for profiling and response-model comparison (with and without history ablation) |
| Target response | `Response` | **Present** (334 / 2,240 = **14.91%**) | **Excluded from clustering.** Supervised target for Campaign War Room response model |
| Complaints | `Complain` | **Present** (21 / 2,240) | **Excluded from clustering.** Profiling only |
| Cost/Revenue constants | `Z_CostContact`, `Z_Revenue` | **Present** (constant) | Dropped from modelling; note Z_CostContact=3, Z_Revenue=11 are dataset constants, not verified real-world unit economics |

## Data Quality Anomalies Found
1. **Unrealistic Birth Years (`Year_Birth < 1920`):** 3 records (`ID=11004` born 1893, `ID=1150` born 1899, `ID=7829` born 1900).
2. **Extreme Income Outlier (`Income > 200,000`):** 1 record (`ID=9432` with `Income=666,666.0`). Next highest income is `162,397.0`.
3. **Skewed Monetary & Income Distributions:**
   - `Income` raw skewness: **6.76** (heavily impacted by the 666,666 outlier)
   - `MntWines`: 1.18 | `MntFruits`: 2.10 | `MntMeatProducts`: 2.08 | `MntFishProducts`: 1.92 | `MntSweetProducts`: 2.14 | `MntGoldProds`: 1.89
4. **Rare / Odd `Marital_Status` Labels:**
   - `Alone` (3), `Absurd` (2), `YOLO` (2)
   - Standardised via explicit mapping in `config/features.yaml`: `Married`/`Together` → `Partnered`; `Single`/`Divorced`/`Widow`/`Alone` → `Single`; `Absurd`/`YOLO` (and any category with `< 10` rows) → `Other`.
5. **Education Labels:**
   - `Graduation` (1,127), `PhD` (486), `Master` (370), `2n Cycle` (203), `Basic` (54)
   - `2n Cycle` is the European Bologna-process equivalent of a Master's degree and is mapped to `Master` (documented in `config/features.yaml`).
6. **Zero Spend / Zero Purchase Cases:**
   - Zero total spend rows: **0** (but code still handles `total_spend == 0` safely for new/uploaded customers)
   - Zero income rows: **0** (code still handles `Income <= 0` safely)
   - Zero Web+Catalog+Store purchase rows: **6** (handled safely in `web_purchase_share` and `deal_share`)
7. **Duplicate Rows Excluding `ID`:**
   - **182** rows match another row on every column except `ID`. Keeping exact behavioural duplicates biases centroids and inflates bootstrap stability. We drop exact non-ID duplicates (keeping the first row) **before** fitting imputers/scalers, and record exact counts in `artifacts/cleaning_report.json`.

## Missing Legacy Notebook Note
At M0 inspection, this workspace contained only `data/raw/marketing_campaign.csv` (no `.git` directory and no legacy `.ipynb` file). The documented v1 issues listed in the project brief are therefore tracked as our before/after checklist in `docs/decisions/002-cleaning-rules.md`. If the original notebook is later placed in `notebooks/legacy/`, it will be preserved unchanged.
