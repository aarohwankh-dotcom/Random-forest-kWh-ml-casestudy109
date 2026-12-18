# Random Forest Building Heating Load Estimator (Case Study 109)

> **Module VIII – Dimensionality Reduction & Ensembles | CO5**  
> **Submitted By:** Aaroh Wankhade (`150096726175`) — B.Tech CSE, ITM Skills University, Kharghar  
> **Live Streamlit App:** [https://random-forest-kwh-ml-casestudy109.streamlit.app/](https://random-forest-kwh-ml-casestudy109.streamlit.app/) *(deploy `app.py` via Streamlit Community Cloud)*

---

## Problem Statement
An energy auditor wants to estimate the annual heating energy (**kWh**) a building requires from five early-stage architectural parameters—**compactness**, **wall area**, **roof area**, **glazing area**, and **orientation**—before the design is finalised. We build and tune a `RandomForestRegressor` on 600 synthetic building designs and deploy a Streamlit comparison app for architects.

---

## Live Design Comparison & Model Visuals

### Design A vs. Design B — Heating Load Sensitivity
![Design Comparison Chart](assets/design_comparison_chart.png)

### Feature Importance (Pandas + Random Forest)
![Feature Importance Chart](assets/feature_importance.png)

### Hyperparameter Tuning (`n_estimators` × `max_depth` by Test RMSE)
![Tuning Chart](assets/tuning_chart.png)

---

## Key Results & Model Justification
| Model | Test RMSE (kWh) | Test R² | Notes |
| :--- | :---: | :---: | :--- |
| **Linear Regression (Baseline)** | `651.64` | `0.9064` | Misses non-linear thermal-bridge & glazing × orientation effects |
| **Tuned Random Forest (`n_estimators=100`, `max_depth=12`)** | **`387.55`** | **`0.9669`** | **40.5% lower test error** |

### Feature Importance Breakdown
| Rank | Architectural Feature | Importance | Share (%) |
| :---: | :--- | :---: | :---: |
| 1 | `compactness` | `0.5773` | **57.73%** |
| 2 | `orientation` | `0.1686` | **16.86%** |
| 3 | `glazing_area` | `0.1445` | **14.45%** |
| 4 | `wall_area` | `0.0643` | **6.43%** |
| 5 | `roof_area` | `0.0452` | **4.52%** |

---

## Deliverables & Repository Structure
```text
├── app.py                             # Streamlit Design A vs B Studio (st.columns + st.metric)
├── heating_load_estimator.ipynb       # Executed Jupyter Notebook (tuning & feature importance)
├── rf_heating_model.joblib            # Saved RandomForestRegressor pipeline
├── building_heating_data.csv          # Synthetic dataset of 600 building designs
├── Case_Study_109_Report.pdf          # University Report + Half-Page Architect Brief
├── Case_Study_109_Presentation.pdf    # 8-slide 16:9 Presentation PDF
├── train_model.py                     # Reproducible training & tuning script
├── tuning_results.csv                 # Full 25-run tuning grid results
├── feature_importance.csv             # Pandas feature importance table
├── model_metadata.json                # Model metrics & metadata
├── requirements.txt                   # Python dependencies
└── assets/                            # Charts for documentation
```

---

## Run Locally
```bash
git clone https://github.com/aarohwankh-dotcom/Random-forest-kWh-ml-casestudy109.git
cd Random-forest-kWh-ml-casestudy109
pip install -r requirements.txt
streamlit run app.py
```
