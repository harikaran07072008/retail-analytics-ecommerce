# End-to-End Retail & E-Commerce Analytics Project

End-to-end e-commerce analytics pipeline in Python (`pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl`) built on the **UCI Online Retail** dataset (`541,909` raw transactions).

## What This Project Covers
1. **Data Auditing & Cleaning:** Removes missing `CustomerID` rows, cancelled invoices (`InvoiceNo` starting with `C`), non-positive quantities/prices, and exact duplicates.
2. **Headline KPIs & Trends:** Total revenue, total orders, unique customers, Average Order Value (AOV), monthly revenue/order trends, and top countries/products.
3. **RFM Customer Segmentation:** Scores customers on Recency, Frequency, and Monetary value into actionable segments (`Champions`, `Loyal Customers`, `Recent / Potential`, `At Risk`, `Hibernating`).
4. **Cohort Retention Analysis:** Monthly customer acquisition cohorts and retention heatmap.
5. **Market Basket Analysis:** Computes Support, Confidence, and Lift for frequently co-purchased product pairs.
6. **Management Excel Export:** Saves a multi-sheet summary workbook (`retail_analytics_report.xlsx`).

## Files
- `retail_analytics.py` — Full standalone Python pipeline.
- `retail_analytics.ipynb` — Executed Jupyter Notebook with inline tables and charts.
- `retail_analytics_report.xlsx` — Multi-sheet Excel report (`KPI_Summary`, `Monthly_Trends`, `Top_Products`, `RFM_Segments`, `Cohort_Retention`, `Market_Basket_Pairs`).
- `rfm_segments.csv` & `market_basket_pairs.csv` — Exported customer segment and product pair tables.
- `outputs/` — Saved charts (`monthly_revenue_trend.png`, `top_countries_products.png`, `rfm_segments.png`, `cohort_retention_heatmap.png`).

## How to Run
```bash
pip install pandas numpy matplotlib seaborn openpyxl jupyter
python retail_analytics.py
```
Or open the interactive notebook:
```bash
jupyter notebook retail_analytics.ipynb
```
