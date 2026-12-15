import os
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from itertools import combinations

BASE_DIR = "artifacts/file_generation/ttl=63d/intermediate/project_bundle"
IMG_DIR = "artifacts/file_generation/ttl=63d/intermediate"
DB_PATH = os.path.join(BASE_DIR, "novaretail_dw.db")
RESULTS_JSON = os.path.join(BASE_DIR, "mining_results.json")

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
})

def load_warehouse_data():
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT f.transaction_id, f.quantity, f.unit_price, f.discount_pct,
               f.gross_sales, f.net_revenue, f.total_cost, f.profit,
               f.shipping_days, f.is_returned,
               d.full_date, d.year, d.quarter, d.month, d.month_name, d.is_weekend,
               c.customer_id, c.segment, c.age_group, c.loyalty_tier, c.signup_year,
               p.product_id, p.product_name, p.category, p.sub_category,
               r.region_name, r.warehouse_hub
        FROM fact_sales f
        JOIN dim_date d ON f.date_key = d.date_key
        JOIN dim_customer c ON f.customer_key = c.customer_key
        JOIN dim_product p ON f.product_key = p.product_key
        JOIN dim_region r ON f.region_key = r.region_key
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    df["full_date"] = pd.to_datetime(df["full_date"])
    return df


def run_eda(df):
    total_rev = float(df["net_revenue"].sum())
    total_prof = float(df["profit"].sum())
    margin_pct = round(total_prof / total_rev * 100, 2)
    return_rate = round(float(df["is_returned"].mean()) * 100, 2)
    avg_order_val = round(float(df["net_revenue"].mean()), 2)
    avg_ship_days = round(float(df["shipping_days"].mean()), 2)

    eda_summary = {
        "total_orders": int(len(df)),
        "unique_customers": int(df["customer_id"].nunique()),
        "total_net_revenue": round(total_rev, 2),
        "total_profit": round(total_prof, 2),
        "profit_margin_pct": margin_pct,
        "return_rate_pct": return_rate,
        "avg_order_value": avg_order_val,
        "avg_shipping_days": avg_ship_days,
    }

    # Chart 1: Monthly Revenue Trend (2024 vs 2025)
    monthly = df.groupby(["year", "month"])["net_revenue"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    for yr, color, marker in [(2024, "#64748B", "o"), (2025, "#1E3A5F", "s")]:
        sub = monthly[monthly["year"] == yr].sort_values("month")
        ax.plot(sub["month"], sub["net_revenue"] / 1e6, marker=marker, linewidth=2.2, color=color, label=str(yr))
    ax.set_title("Monthly Net Revenue Trend (2024 vs. 2025)", fontsize=12, fontweight="bold", color="#1E3A5F", pad=22)
    ax.set_xlabel("Month", fontsize=10)
    ax.set_ylabel("Net Revenue (M EGP)", fontsize=10)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.margins(x=0.04, y=0.15)
    ax.legend(bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2, frameon=False, fontsize=10)
    plt.tight_layout()
    chart1_path = os.path.join(IMG_DIR, "chart_1_eda_trends.png")
    plt.savefig(chart1_path, bbox_inches="tight")
    plt.close()

    return eda_summary


def kmeans_numpy(X, k=4, max_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=k, replace=False)
    centroids = X[idx].copy()
    for _ in range(max_iter):
        dists = cdist(X, centroids, metric="euclidean")
        labels = np.argmin(dists, axis=1)
        new_centroids = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j] for j in range(k)])
        if np.allclose(centroids, new_centroids, atol=1e-6):
            break
        centroids = new_centroids
    inertia = float(np.sum(np.min(cdist(X, centroids, metric="euclidean"), axis=1) ** 2))
    return labels, centroids, inertia


def silhouette_score_numpy(X, labels):
    dists = cdist(X, X, metric="euclidean")
    n = len(X)
    unique_labels = np.unique(labels)
    s_vals = np.zeros(n)
    for i in range(n):
        own_label = labels[i]
        own_mask = (labels == own_label)
        own_mask[i] = False
        a_i = dists[i, own_mask].mean() if np.any(own_mask) else 0.0
        b_i = min(dists[i, labels == other].mean() for other in unique_labels if other != own_label)
        s_vals[i] = (b_i - a_i) / max(a_i, b_i) if max(a_i, b_i) > 0 else 0.0
    return float(s_vals.mean())


def run_rfm_clustering(df):
    snapshot_date = df["full_date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_id").agg(
        recency=("full_date", lambda x: (snapshot_date - x.max()).days),
        frequency=("transaction_id", "count"),
        monetary=("net_revenue", "sum"),
    ).reset_index()

    X = rfm[["recency", "frequency", "monetary"]].values.astype(float)
    X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)

    # Evaluate k=3..5 and pick k=4
    k_metrics = {}
    for k in [3, 4, 5]:
        lbls, _, inert = kmeans_numpy(X_scaled, k=k, seed=42)
        sil = silhouette_score_numpy(X_scaled, lbls)
        k_metrics[str(k)] = {"inertia": round(inert, 2), "silhouette": round(sil, 4)}

    labels, _, inertia = kmeans_numpy(X_scaled, k=4, seed=42)
    sil_score = silhouette_score_numpy(X_scaled, labels)
    rfm["cluster"] = labels

    prof = rfm.groupby("cluster").agg(
        customers=("customer_id", "count"),
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).reset_index()

    # Rank clusters by avg_monetary descending to assign intuitive business names
    prof = prof.sort_values("avg_monetary", ascending=False).reset_index(drop=True)
    name_map = {
        prof.loc[0, "cluster"]: "Champions",
        prof.loc[1, "cluster"]: "Loyal Customers",
        prof.loc[2, "cluster"]: "Potential / Active",
        prof.loc[3, "cluster"]: "At-Risk / Hibernating",
    }
    prof["segment_name"] = prof["cluster"].map(name_map)
    rfm["segment_name"] = rfm["cluster"].map(name_map)

    # Chart 2: RFM Clusters (Recency vs Monetary)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    palette = {
        "Champions": "#1E3A5F",
        "Loyal Customers": "#0D9488",
        "Potential / Active": "#D97706",
        "At-Risk / Hibernating": "#DC2626",
    }
    for seg_name, color in palette.items():
        sub = rfm[rfm["segment_name"] == seg_name]
        ax.scatter(sub["recency"], sub["monetary"] / 1000.0, s=26, alpha=0.72, color=color, label=seg_name)
    ax.set_title("Customer Segmentation (K-Means RFM, k=4)", fontsize=12, fontweight="bold", color="#1E3A5F", pad=24)
    ax.set_xlabel("Recency (Days Since Last Order)", fontsize=10)
    ax.set_ylabel("Total Spend (k EGP)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2, frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "chart_2_clustering_rfm.png"), bbox_inches="tight")
    plt.close()

    return {
        "selected_k": 4,
        "silhouette_score": round(sil_score, 4),
        "inertia": round(inertia, 2),
        "k_comparison": k_metrics,
        "clusters": prof[["segment_name", "customers", "avg_recency", "avg_frequency", "avg_monetary"]].round(2).to_dict(orient="records"),
    }


def run_return_classification(df):
    # Logistic Regression from scratch using scipy.optimize.minimize
    feat_df = df[["discount_pct", "shipping_days", "quantity", "net_revenue"]].copy()
    feat_df["is_apparel"] = (df["category"] == "Apparel").astype(float)
    feat_df["is_vip_tier"] = df["loyalty_tier"].isin(["Gold", "Platinum"]).astype(float)

    X = feat_df.values.astype(float)
    y = df["is_returned"].values.astype(float)

    # 80/20 deterministic split
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = perm[:split], perm[split:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train_s = np.column_stack([np.ones(len(X_train)), (X_train - mean) / std])
    X_test_s = np.column_stack([np.ones(len(X_test)), (X_test - mean) / std])

    # Class-weighted binary cross-entropy to handle imbalance (~26% positive)
    pos_weight = float((len(y_train) - y_train.sum()) / max(1.0, y_train.sum()))

    def loss_fn(w):
        z = np.clip(X_train_s @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        loss = -np.mean(pos_weight * y_train * np.log(p) + (1 - y_train) * np.log(1 - p))
        reg = 0.01 * np.sum(w[1:] ** 2)
        return loss + reg

    res = minimize(loss_fn, np.zeros(X_train_s.shape[1]), method="BFGS")
    w_opt = res.x

    probs_test = 1.0 / (1.0 + np.exp(-np.clip(X_test_s @ w_opt, -30, 30)))
    preds_test = (probs_test >= 0.5).astype(int)

    tp = int(np.sum((preds_test == 1) & (y_test == 1)))
    tn = int(np.sum((preds_test == 0) & (y_test == 0)))
    fp = int(np.sum((preds_test == 1) & (y_test == 0)))
    fn = int(np.sum((preds_test == 0) & (y_test == 1)))

    accuracy = (tp + tn) / len(y_test)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    # Feature importance (absolute standardized coefficients)
    feature_names = ["Discount %", "Shipping Days", "Quantity", "Net Revenue", "Apparel Category", "VIP Loyalty"]
    coefs = w_opt[1:]
    imp_df = pd.DataFrame({"feature": feature_names, "coefficient": coefs, "abs_coef": np.abs(coefs)}).sort_values("abs_coef", ascending=True)

    # Chart 3: Feature Drivers of Order Returns
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    colors = ["#DC2626" if c > 0 else "#0D9488" for c in imp_df["coefficient"]]
    ax.barh(imp_df["feature"], imp_df["coefficient"], color=colors, height=0.55)
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_title("Return Risk Drivers (Logistic Regression Standardized Weights)", fontsize=11.5, fontweight="bold", color="#1E3A5F", pad=12)
    ax.set_xlabel("Log-Odds Weight (+ Increases Return Risk / - Reduces Risk)", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.margins(x=0.18, y=0.12)
    for idx_b, val in enumerate(imp_df["coefficient"]):
        offset = 0.03 if val >= 0 else -0.03
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, idx_b, f"{val:+.2f}", va="center", ha=ha, fontsize=9, fontweight="bold", color="#1F2933")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "chart_3_mining_metrics.png"), bbox_inches="tight")
    plt.close()

    return {
        "model": "Class-Weighted Logistic Regression",
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "feature_weights": imp_df[["feature", "coefficient"]].round(3).to_dict(orient="records"),
    }


def run_association_rules(df):
    # Customer-level basket of sub-categories
    baskets = df.groupby("customer_id")["sub_category"].apply(set).tolist()
    n_baskets = len(baskets)

    item_counts = {}
    pair_counts = {}
    for b in baskets:
        for item in b:
            item_counts[item] = item_counts.get(item, 0) + 1
        for a, c in combinations(sorted(b), 2):
            pair_counts[(a, c)] = pair_counts.get((a, c), 0) + 1

    rules = []
    for (a, b), count_ab in pair_counts.items():
        sup_ab = count_ab / n_baskets
        if sup_ab < 0.08:
            continue
        sup_a = item_counts[a] / n_baskets
        sup_b = item_counts[b] / n_baskets
        conf_ab = sup_ab / sup_a
        lift_ab = conf_ab / sup_b
        rules.append({
            "antecedent": a,
            "consequent": b,
            "support": round(sup_ab, 3),
            "confidence": round(conf_ab, 3),
            "lift": round(lift_ab, 3),
        })
    rules = sorted(rules, key=lambda x: x["lift"], reverse=True)[:5]
    return rules


if __name__ == "__main__":
    df = load_warehouse_data()
    eda = run_eda(df)
    clustering = run_rfm_clustering(df)
    classification = run_return_classification(df)
    assoc_rules = run_association_rules(df)

    results = {
        "eda": eda,
        "clustering": clustering,
        "classification": classification,
        "association_rules": assoc_rules,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("EDA:", eda)
    print("Clustering:", clustering)
    print("Classification:", classification)
    print("Top Association Rules:", assoc_rules)
