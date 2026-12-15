import os
import json
import sqlite3
import numpy as np
import pandas as pd

BASE_DIR = "artifacts/file_generation/ttl=63d/intermediate/project_bundle"
PBI_DIR = os.path.join(BASE_DIR, "powerbi_data")
os.makedirs(PBI_DIR, exist_ok=True)

DB_PATH = os.path.join(BASE_DIR, "novaretail_dw.db")
RAW_CSV_PATH = os.path.join(BASE_DIR, "raw_retail_transactions.csv")
OLAP_JSON_PATH = os.path.join(BASE_DIR, "olap_results.json")

def generate_raw_dataset(seed=42, n_orders=4800):
    rng = np.random.default_rng(seed)

    regions = [
        ("Greater Cairo", "Egypt", "Cairo Central Hub"),
        ("Alexandria & Delta", "Egypt", "Alexandria Port Hub"),
        ("Upper Egypt", "Egypt", "Assiut Regional Hub"),
        ("Canal & Sinai", "Egypt", "Ismailia Logistics Hub"),
    ]

    products = [
        ("P001", "Wireless Noise-Canceling Headphones", "Electronics", "Audio", 1400, 2200),
        ("P002", "Bluetooth Portable Speaker", "Electronics", "Audio", 650, 1100),
        ("P003", "Smart Fitness Watch Pro", "Electronics", "Wearables", 1800, 2900),
        ("P004", "USB-C Fast Charging Hub", "Electronics", "Accessories", 280, 520),
        ("P005", "27-inch IPS Office Monitor", "Electronics", "Displays", 4200, 6100),
        ("P006", "Ergonomic Mesh Office Chair", "Furniture", "Seating", 2600, 4100),
        ("P007", "Adjustable Standing Desk", "Furniture", "Desks", 4800, 7200),
        ("P008", "LED Desk Task Lamp", "Furniture", "Lighting", 320, 580),
        ("P009", "Modular Bookshelf 4-Tier", "Furniture", "Storage", 1100, 1850),
        ("P010", "Espresso Coffee Maker", "Home Appliances", "Kitchen", 2400, 3800),
        ("P011", "Air Fryer Digital 5L", "Home Appliances", "Kitchen", 1900, 3100),
        ("P012", "HEPA Air Purifier", "Home Appliances", "Climate", 2700, 4200),
        ("P013", "Cordless Stick Vacuum", "Home Appliances", "Cleaning", 3100, 4900),
        ("P014", "Cotton Oxford Shirt", "Apparel", "Men's Wear", 350, 680),
        ("P015", "Running Sneakers Pro", "Apparel", "Footwear", 850, 1550),
        ("P016", "Waterproof Laptop Backpack", "Apparel", "Bags", 480, 920),
        ("P017", "Linen Casual Blazer", "Apparel", "Women's Wear", 900, 1650),
        ("P018", "Ceramic Pour-Over Set", "Home & Living", "Dining", 290, 550),
        ("P019", "Memory Foam Pillow", "Home & Living", "Bedding", 260, 490),
        ("P020", "Stainless Insulated Flask", "Home & Living", "Drinkware", 180, 360),
    ]

    n_customers = 600
    segments = ["Consumer", "Corporate", "Home Office"]
    age_groups = ["18-24", "25-34", "35-44", "45-54", "55+"]
    loyalty_tiers = ["Bronze", "Silver", "Gold", "Platinum"]

    customers = []
    for i in range(1, n_customers + 1):
        seg = rng.choice(segments, p=[0.55, 0.25, 0.20])
        tier = rng.choice(loyalty_tiers, p=[0.40, 0.30, 0.20, 0.10])
        reg = regions[rng.integers(0, len(regions))]
        customers.append({
            "customer_id": f"CUST-{i:04d}",
            "segment": seg,
            "age_group": rng.choice(age_groups, p=[0.15, 0.35, 0.28, 0.14, 0.08]),
            "city": reg[0],
            "signup_year": int(rng.choice([2022, 2023, 2024, 2025], p=[0.20, 0.30, 0.30, 0.20])),
            "loyalty_tier": tier,
            "base_region_idx": regions.index(reg),
        })
    cust_df = pd.DataFrame(customers)

    # Generate dates across 2024-01-01 to 2025-12-31 (2 full years)
    all_dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    # Seasonal weights: Q4 (Nov/Dec) higher, slight growth in 2025
    weights = np.array([
        (1.35 if d.month in [11, 12] else (1.15 if d.month in [3, 6, 7] else 0.92)) *
        (1.18 if d.year == 2025 else 1.0)
        for d in all_dates
    ])
    weights /= weights.sum()

    rows = []
    for idx in range(1, n_orders + 1):
        c = cust_df.iloc[rng.integers(0, n_customers)]
        p = products[rng.integers(0, len(products))]
        # 85% order from customer's home region, 15% elsewhere
        if rng.random() < 0.85:
            reg = regions[c["base_region_idx"]]
        else:
            reg = regions[rng.integers(0, len(regions))]

        order_date = pd.Timestamp(rng.choice(all_dates, p=weights))
        qty = int(rng.choice([1, 2, 3, 4, 5], p=[0.52, 0.25, 0.13, 0.06, 0.04]))
        if c["segment"] == "Corporate" and rng.random() < 0.4:
            qty += int(rng.integers(1, 4))

        discount_pct = float(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30], p=[0.35, 0.20, 0.20, 0.12, 0.08, 0.05]))
        # Upper Egypt & Canal have slightly longer shipping
        base_ship = 2 if reg[0] == "Greater Cairo" else (3 if reg[0] == "Alexandria & Delta" else 5)
        shipping_days = int(max(1, base_ship + rng.integers(-1, 4)))

        # Return probability driven by high discount, slow shipping, and category
        logit = -2.6 + 5.5 * discount_pct + 0.35 * shipping_days + (0.55 if p[2] == "Apparel" else 0.0) - (0.45 if c["loyalty_tier"] in ["Gold", "Platinum"] else 0.0)
        prob_return = 1.0 / (1.0 + np.exp(-logit))
        is_returned = int(rng.random() < prob_return)

        # Introduce realistic raw-data messiness (~2% dirty records for ETL to clean)
        date_str = order_date.strftime("%Y-%m-%d")
        if rng.random() < 0.015:
            date_str = order_date.strftime("%d/%m/%Y")  # inconsistent date format
        cat_str = p[2]
        if rng.random() < 0.015:
            cat_str = f"  {cat_str.lower()} "  # whitespace & casing issue
        disc_val = discount_pct
        if rng.random() < 0.01:
            disc_val = np.nan  # missing discount

        rows.append({
            "transaction_id": f"TRX-{idx:05d}",
            "order_date": date_str,
            "customer_id": c["customer_id"],
            "segment": c["segment"],
            "age_group": c["age_group"],
            "loyalty_tier": c["loyalty_tier"],
            "signup_year": c["signup_year"],
            "product_id": p[0],
            "product_name": p[1],
            "category": cat_str,
            "sub_category": p[3],
            "unit_cost": p[4],
            "unit_price": p[5],
            "quantity": qty,
            "discount_pct": disc_val,
            "region_name": reg[0],
            "country": reg[1],
            "warehouse_hub": reg[2],
            "shipping_days": shipping_days,
            "is_returned": is_returned,
        })

    raw_df = pd.DataFrame(rows)
    # Add 25 duplicate rows to test deduplication in ETL
    dups = raw_df.sample(25, random_state=seed)
    raw_df = pd.concat([raw_df, dups], ignore_index=True)
    raw_df.to_csv(RAW_CSV_PATH, index=False)
    print(f"Generated raw dataset: {len(raw_df)} rows -> {RAW_CSV_PATH}")
    return raw_df


def run_etl_and_build_dw():
    raw_df = pd.read_csv(RAW_CSV_PATH)
    initial_rows = len(raw_df)

    # 1. Deduplicate
    df = raw_df.drop_duplicates(subset=["transaction_id"]).copy()
    dedup_removed = initial_rows - len(df)

    # 2. Standardize dates
    df["order_date_clean"] = pd.to_datetime(df["order_date"], format="mixed", dayfirst=True)

    # 3. Standardize text fields (trim & title-case)
    df["category"] = df["category"].astype(str).str.strip().str.title()
    df["sub_category"] = df["sub_category"].astype(str).str.strip().str.title()
    df["region_name"] = df["region_name"].astype(str).str.strip()

    # 4. Impute missing discount_pct with 0.0
    missing_disc = int(df["discount_pct"].isna().sum())
    df["discount_pct"] = df["discount_pct"].fillna(0.0)

    # 5. Compute financial metrics
    df["gross_sales"] = (df["unit_price"] * df["quantity"]).round(2)
    df["net_revenue"] = (df["gross_sales"] * (1.0 - df["discount_pct"])).round(2)
    df["total_cost"] = (df["unit_cost"] * df["quantity"]).round(2)
    df["profit"] = (df["net_revenue"] - df["total_cost"]).round(2)

    # Build Dimension Tables
    # dim_date
    unique_dates = pd.DataFrame({"full_date": sorted(df["order_date_clean"].unique())})
    unique_dates["date_key"] = unique_dates["full_date"].dt.strftime("%Y%m%d").astype(int)
    unique_dates["year"] = unique_dates["full_date"].dt.year
    unique_dates["quarter"] = "Q" + unique_dates["full_date"].dt.quarter.astype(str)
    unique_dates["month"] = unique_dates["full_date"].dt.month
    unique_dates["month_name"] = unique_dates["full_date"].dt.strftime("%b")
    unique_dates["day_of_week"] = unique_dates["full_date"].dt.day_name()
    unique_dates["is_weekend"] = unique_dates["day_of_week"].isin(["Friday", "Saturday"]).astype(int)
    unique_dates["full_date_str"] = unique_dates["full_date"].dt.strftime("%Y-%m-%d")
    dim_date = unique_dates[["date_key", "full_date_str", "year", "quarter", "month", "month_name", "day_of_week", "is_weekend"]].rename(columns={"full_date_str": "full_date"})

    # dim_customer
    dim_customer = df[["customer_id", "segment", "age_group", "loyalty_tier", "signup_year"]].drop_duplicates("customer_id").sort_values("customer_id").reset_index(drop=True)
    dim_customer.insert(0, "customer_key", range(1, len(dim_customer) + 1))

    # dim_product
    dim_product = df[["product_id", "product_name", "category", "sub_category", "unit_cost", "unit_price"]].drop_duplicates("product_id").sort_values("product_id").reset_index(drop=True)
    dim_product.insert(0, "product_key", range(1, len(dim_product) + 1))

    # dim_region
    dim_region = df[["region_name", "country", "warehouse_hub"]].drop_duplicates("region_name").sort_values("region_name").reset_index(drop=True)
    dim_region.insert(0, "region_key", range(1, len(dim_region) + 1))

    # Map surrogate keys to fact_sales
    df["date_key"] = df["order_date_clean"].dt.strftime("%Y%m%d").astype(int)
    df = df.merge(dim_customer[["customer_id", "customer_key"]], on="customer_id", how="left")
    df = df.merge(dim_product[["product_id", "product_key"]], on="product_id", how="left")
    df = df.merge(dim_region[["region_name", "region_key"]], on="region_name", how="left")

    fact_sales = df[[
        "transaction_id", "date_key", "customer_key", "product_key", "region_key",
        "quantity", "unit_price", "discount_pct", "gross_sales", "net_revenue",
        "total_cost", "profit", "shipping_days", "is_returned"
    ]].copy()

    # Load into SQLite Star Schema DW
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    dim_date.to_sql("dim_date", conn, index=False, if_exists="replace")
    dim_customer.to_sql("dim_customer", conn, index=False, if_exists="replace")
    dim_product.to_sql("dim_product", conn, index=False, if_exists="replace")
    dim_region.to_sql("dim_region", conn, index=False, if_exists="replace")
    fact_sales.to_sql("fact_sales", conn, index=False, if_exists="replace")

    # Export Power BI ready CSVs
    dim_date.to_csv(os.path.join(PBI_DIR, "dim_date.csv"), index=False)
    dim_customer.to_csv(os.path.join(PBI_DIR, "dim_customer.csv"), index=False)
    dim_product.to_csv(os.path.join(PBI_DIR, "dim_product.csv"), index=False)
    dim_region.to_csv(os.path.join(PBI_DIR, "dim_region.csv"), index=False)
    fact_sales.to_csv(os.path.join(PBI_DIR, "fact_sales.csv"), index=False)

    etl_summary = {
        "initial_raw_rows": initial_rows,
        "duplicates_removed": dedup_removed,
        "missing_discounts_imputed": missing_disc,
        "clean_fact_rows": len(fact_sales),
        "dim_date_rows": len(dim_date),
        "dim_customer_rows": len(dim_customer),
        "dim_product_rows": len(dim_product),
        "dim_region_rows": len(dim_region),
    }
    print("ETL Summary:", etl_summary)

    # Execute 5 OLAP Operations
    olap_queries = {
        "1_Slice": {
            "description": "Slice on Year = 2025: Total Revenue, Profit, and Orders by Product Category.",
            "sql": """
                SELECT p.category,
                       COUNT(f.transaction_id) AS total_orders,
                       ROUND(SUM(f.net_revenue), 2) AS total_revenue,
                       ROUND(SUM(f.profit), 2) AS total_profit
                FROM fact_sales f
                JOIN dim_date d ON f.date_key = d.date_key
                JOIN dim_product p ON f.product_key = p.product_key
                WHERE d.year = 2025
                GROUP BY p.category
                ORDER BY total_revenue DESC;
            """
        },
        "2_Dice": {
            "description": "Dice on Region IN ('Greater Cairo', 'Alexandria & Delta') AND Category = 'Electronics' AND Year = 2025.",
            "sql": """
                SELECT r.region_name,
                       d.quarter,
                       COUNT(f.transaction_id) AS orders,
                       ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                       ROUND(SUM(f.profit), 2) AS profit
                FROM fact_sales f
                JOIN dim_date d ON f.date_key = d.date_key
                JOIN dim_product p ON f.product_key = p.product_key
                JOIN dim_region r ON f.region_key = r.region_key
                WHERE r.region_name IN ('Greater Cairo', 'Alexandria & Delta')
                  AND p.category = 'Electronics'
                  AND d.year = 2025
                GROUP BY r.region_name, d.quarter
                ORDER BY r.region_name, d.quarter;
            """
        },
        "3_Roll_Up": {
            "description": "Roll-Up from Sub-Category/Quarter up to Category & Year level.",
            "sql": """
                SELECT d.year,
                       p.category,
                       SUM(f.quantity) AS units_sold,
                       ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                       ROUND(SUM(f.profit), 2) AS total_profit
                FROM fact_sales f
                JOIN dim_date d ON f.date_key = d.date_key
                JOIN dim_product p ON f.product_key = p.product_key
                GROUP BY d.year, p.category
                ORDER BY d.year, net_revenue DESC;
            """
        },
        "4_Drill_Down": {
            "description": "Drill-Down from Electronics Category into Sub-Categories across 2025 Quarters.",
            "sql": """
                SELECT p.sub_category,
                       d.quarter,
                       COUNT(f.transaction_id) AS orders,
                       ROUND(SUM(f.net_revenue), 2) AS net_revenue,
                       ROUND(AVG(f.discount_pct) * 100, 1) AS avg_discount_pct
                FROM fact_sales f
                JOIN dim_date d ON f.date_key = d.date_key
                JOIN dim_product p ON f.product_key = p.product_key
                WHERE p.category = 'Electronics' AND d.year = 2025
                GROUP BY p.sub_category, d.quarter
                ORDER BY p.sub_category, d.quarter;
            """
        },
        "5_Pivot": {
            "description": "Pivot (Cross-Tab) of Net Revenue by Product Category (rows) vs. Region (columns).",
            "sql": """
                SELECT p.category,
                       ROUND(SUM(CASE WHEN r.region_name = 'Greater Cairo' THEN f.net_revenue ELSE 0 END), 2) AS Greater_Cairo,
                       ROUND(SUM(CASE WHEN r.region_name = 'Alexandria & Delta' THEN f.net_revenue ELSE 0 END), 2) AS Alex_Delta,
                       ROUND(SUM(CASE WHEN r.region_name = 'Upper Egypt' THEN f.net_revenue ELSE 0 END), 2) AS Upper_Egypt,
                       ROUND(SUM(CASE WHEN r.region_name = 'Canal & Sinai' THEN f.net_revenue ELSE 0 END), 2) AS Canal_Sinai
                FROM fact_sales f
                JOIN dim_product p ON f.product_key = p.product_key
                JOIN dim_region r ON f.region_key = r.region_key
                GROUP BY p.category
                ORDER BY Greater_Cairo DESC;
            """
        }
    }

    olap_outputs = {"etl_summary": etl_summary, "operations": {}}
    for op_name, op_info in olap_queries.items():
        res_df = pd.read_sql_query(op_info["sql"], conn)
        olap_outputs["operations"][op_name] = {
            "description": op_info["description"],
            "sql": op_info["sql"].strip(),
            "rows": res_df.to_dict(orient="records"),
        }
        print(f"\n--- {op_name} ---")
        print(res_df.to_string(index=False))

    with open(OLAP_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(olap_outputs, f, indent=2)

    conn.close()
    print(f"\nSaved DW to {DB_PATH} and OLAP results to {OLAP_JSON_PATH}")

if __name__ == "__main__":
    generate_raw_dataset()
    run_etl_and_build_dw()
