# NovaRetail — BIDM 4th Year MIS Capstone Project

Complete implementation of all 7 stages for the **Business Intelligence & Data Mining (BIDM)** course project.

## Included Files
1. `etl_and_olap.py` — Generates `raw_retail_transactions.csv`, performs ETL cleaning, builds the Star Schema SQLite Data Warehouse (`novaretail_dw.db`), exports Power BI-ready CSVs to `powerbi_data/`, and executes all 5 OLAP operations (`olap_results.json`).
2. `bidm_analysis_and_mining.py` — Connects to `novaretail_dw.db`, runs Stage 4 (EDA) and Stage 5 (K-Means RFM Clustering, Logistic Regression Return-Risk Classification, and Sub-Category Association Rules), and exports `mining_results.json` + charts.
3. `BIDM_Analysis_Notebook.ipynb` — Jupyter Notebook version of the Python EDA and Data Mining workflow.
4. `streamlit_app.py` — Stage 6 interactive Python dashboard (Streamlit + Plotly) connected to `novaretail_dw.db`.
5. `powerbi_data/` — Cleaned `fact_sales.csv`, `dim_date.csv`, `dim_customer.csv`, `dim_product.csv`, and `dim_region.csv` ready to import into Microsoft Power BI Desktop.

## How to Run Locally
```bash
pip install -r requirements.txt
python etl_and_olap.py
python bidm_analysis_and_mining.py
streamlit run streamlit_app.py
```
