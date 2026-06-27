"""
=============================================================
  AI-Powered Retail Demand Forecasting System — Flask Backend
=============================================================
Serves both the static SPA frontend **and** RESTful API endpoints
that power every page: dashboard KPIs, EDA charts, model
comparison, prediction, what-if analysis, alerts, monitoring,
and dynamic retraining.
"""

import os, json, time, traceback
import pandas as pd
import numpy as np
import joblib
from flask import Flask, jsonify, request, send_from_directory, send_file
from flask_cors import CORS
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app)

DATA_PATH = "retail_complex_10000.csv"
MODELS_DIR = "models"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()


def _load_models():
    models = {}
    results = {}
    if os.path.exists(os.path.join(MODELS_DIR, "model_results.pkl")):
        names = ["Linear Regression", "Decision Tree", "Random Forest", "XGBoost"]
        for n in names:
            p = os.path.join(MODELS_DIR, f"{n.replace(' ','_').lower()}_pipeline.pkl")
            if os.path.exists(p):
                models[n] = joblib.load(p)
        results = joblib.load(os.path.join(MODELS_DIR, "model_results.pkl"))
    return models, results


# Pre-load once at startup
_models_cache = {}
_results_cache = {}

def _ensure_models():
    global _models_cache, _results_cache
    if not _models_cache:
        _models_cache, _results_cache = _load_models()
    return _models_cache, _results_cache

# ---------------------------------------------------------------------------
# Serve SPA
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_file("static/index.html")


# ---------------------------------------------------------------------------
# API: Dashboard Summary / KPIs
# ---------------------------------------------------------------------------
@app.route("/api/dashboard")
def api_dashboard():
    df = _load_data()
    if df.empty:
        return jsonify({"error": "No data loaded"}), 404

    models, results = _ensure_models()
    best_model_name = max(results, key=lambda k: results[k]["R2"]) if results else "N/A"

    total_revenue = float((df["Price"] * df["Quantity"]).sum())
    avg_demand = float(df["Quantity"].mean())
    total_records = len(df)

    # Monthly sales trend
    monthly = df.groupby("Month").agg(
        total_qty=("Quantity", "sum"),
        avg_qty=("Quantity", "mean"),
        total_rev=("Price", lambda x: (x * df.loc[x.index, "Quantity"]).sum()),
    ).reset_index()

    # Category distribution
    cat_dist = df.groupby("Category")["Quantity"].sum().reset_index()

    # Regional distribution
    reg_dist = df.groupby("Region")["Quantity"].sum().reset_index()

    # Alerts – demand spikes
    mean_q = df["Quantity"].mean()
    std_q = df["Quantity"].std()
    recent = df.tail(300)
    spikes = recent[recent["Quantity"] > mean_q + 1.8 * std_q]
    alert_count = len(spikes)
    top_alerts = []
    for _, row in spikes.nlargest(5, "Quantity").iterrows():
        top_alerts.append({
            "category": str(row["Category"]),
            "region": str(row["Region"]),
            "quantity": int(row["Quantity"]),
            "price": float(row["Price"]),
        })

    return jsonify({
        "total_records": total_records,
        "total_revenue": total_revenue,
        "avg_demand": round(avg_demand, 1),
        "best_model": best_model_name,
        "alert_count": alert_count,
        "monthly_trend": {
            "months": monthly["Month"].tolist(),
            "total_qty": monthly["total_qty"].tolist(),
            "avg_qty": [round(v, 1) for v in monthly["avg_qty"].tolist()],
        },
        "category_dist": {
            "labels": cat_dist["Category"].tolist(),
            "values": cat_dist["Quantity"].tolist(),
        },
        "region_dist": {
            "labels": reg_dist["Region"].tolist(),
            "values": reg_dist["Quantity"].tolist(),
        },
        "top_alerts": top_alerts,
        "categories": sorted(df["Category"].unique().tolist()),
        "regions": sorted(df["Region"].unique().tolist()),
        "segments": sorted(df["Segment"].unique().tolist()),
        "sub_categories": sorted(df["Sub-Category"].unique().tolist()),
    })


# ---------------------------------------------------------------------------
# API: Full EDA / Data Analysis
# ---------------------------------------------------------------------------
@app.route("/api/eda")
def api_eda():
    df = _load_data()
    if df.empty:
        return jsonify({"error": "No data"}), 404

    # 1. Monthly sales trend
    monthly = df.groupby("Month")["Quantity"].agg(["sum", "mean"]).reset_index()
    monthly.columns = ["Month", "total", "avg"]

    # 2. Category-wise analysis
    cat = df.groupby("Category").agg(
        total_qty=("Quantity", "sum"),
        avg_qty=("Quantity", "mean"),
        avg_price=("Price", "mean"),
        avg_discount=("Discount", "mean"),
    ).reset_index()

    # 3. Regional analysis
    reg = df.groupby("Region").agg(
        total_qty=("Quantity", "sum"),
        avg_qty=("Quantity", "mean"),
    ).reset_index()

    # 4. Discount vs Quantity (binned)
    df["Discount_Bin"] = pd.cut(df["Discount"], bins=10)
    disc_qty = df.groupby("Discount_Bin", observed=True)["Quantity"].mean().reset_index()
    disc_qty["Discount_Bin"] = disc_qty["Discount_Bin"].astype(str)

    # 5. Price vs Demand (binned)
    df["Price_Bin"] = pd.cut(df["Price"], bins=15)
    price_qty = df.groupby("Price_Bin", observed=True)["Quantity"].mean().reset_index()
    price_qty["Price_Bin"] = price_qty["Price_Bin"].astype(str)

    # 6. Correlation heatmap
    num_cols = ["Month", "Year", "Discount", "Price", "Quantity", "Lag_1", "Rolling_Mean"]
    corr = df[num_cols].corr()

    # 7. Category-Region cross-tab
    cross = df.groupby(["Category", "Region"])["Quantity"].sum().reset_index()

    # 8. Segment analysis
    seg = df.groupby("Segment").agg(
        total_qty=("Quantity", "sum"),
        avg_qty=("Quantity", "mean"),
    ).reset_index()

    # 9. Yearly trend
    yearly = df.groupby("Year")["Quantity"].agg(["sum", "mean"]).reset_index()
    yearly.columns = ["Year", "total", "avg"]

    return jsonify({
        "monthly": {"months": monthly["Month"].tolist(), "total": monthly["total"].tolist(), "avg": [round(v, 1) for v in monthly["avg"].tolist()]},
        "category": {c: {k: round(float(v), 2) for k, v in row.items() if k != "Category"} for c, row in zip(cat["Category"], cat.to_dict("records"))},
        "category_labels": cat["Category"].tolist(),
        "category_total_qty": cat["total_qty"].tolist(),
        "category_avg_price": [round(v, 2) for v in cat["avg_price"].tolist()],
        "category_avg_discount": [round(v * 100, 1) for v in cat["avg_discount"].tolist()],
        "region": {"labels": reg["Region"].tolist(), "total": reg["total_qty"].tolist(), "avg": [round(v, 1) for v in reg["avg_qty"].tolist()]},
        "discount_impact": {"bins": disc_qty["Discount_Bin"].tolist(), "avg_qty": [round(v, 1) for v in disc_qty["Quantity"].tolist()]},
        "price_demand": {"bins": price_qty["Price_Bin"].tolist(), "avg_qty": [round(v, 1) for v in price_qty["Quantity"].tolist()]},
        "correlation": {"labels": num_cols, "matrix": [[round(corr.iloc[i, j], 3) for j in range(len(num_cols))] for i in range(len(num_cols))]},
        "cross_tab": {"categories": cross["Category"].tolist(), "regions": cross["Region"].tolist(), "values": cross["Quantity"].tolist()},
        "segment": {"labels": seg["Segment"].tolist(), "total": seg["total_qty"].tolist(), "avg": [round(v, 1) for v in seg["avg_qty"].tolist()]},
        "yearly": {"years": yearly["Year"].tolist(), "total": yearly["total"].tolist(), "avg": [round(v, 1) for v in yearly["avg"].tolist()]},
    })


# ---------------------------------------------------------------------------
# API: Model Comparison
# ---------------------------------------------------------------------------
@app.route("/api/models")
def api_models():
    _, results = _ensure_models()
    if not results:
        return jsonify({"error": "No trained models"}), 404

    rows = []
    for name, m in results.items():
        rows.append({"name": name, "r2": round(m["R2"], 4), "mae": round(m["MAE"], 4), "rmse": round(m["RMSE"], 4)})

    best = max(rows, key=lambda r: r["r2"])
    return jsonify({"models": rows, "best": best["name"]})


# ---------------------------------------------------------------------------
# API: Predict / Forecast
# ---------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    models, _ = _ensure_models()
    best = models.get("XGBoost") or (list(models.values())[0] if models else None)
    if not best:
        return jsonify({"error": "No model available"}), 404

    d = request.json
    input_df = pd.DataFrame([{
        "Month": int(d.get("month", 6)),
        "Year": int(d.get("year", 2024)),
        "Category": d.get("category", "Electronics"),
        "Sub-Category": d.get("sub_category", "Laptop"),
        "Region": d.get("region", "North"),
        "Segment": d.get("segment", "Consumer"),
        "Discount": float(d.get("discount", 0.1)),
        "Price": float(d.get("price", 100)),
        "Lag_1": float(d.get("lag_1", 50)),
        "Rolling_Mean": float(d.get("rolling_mean", 55)),
    }])

    pred = float(best.predict(input_df)[0])

    # Confidence – simple heuristic based on how close inputs are to training dist
    df = _load_data()
    cat_avg = df[df["Category"] == input_df["Category"].iloc[0]]["Quantity"].mean()
    confidence = max(0, min(100, 100 - abs(pred - cat_avg) / (cat_avg + 1) * 30))

    # Trend direction
    trend = "📈 Upward" if pred > cat_avg else "📉 Downward" if pred < cat_avg * 0.8 else "➡️ Stable"

    return jsonify({
        "predicted_demand": round(pred, 1),
        "confidence": round(confidence, 1),
        "trend": trend,
        "category_avg": round(cat_avg, 1),
    })


# ---------------------------------------------------------------------------
# API: What-If Analysis
# ---------------------------------------------------------------------------
@app.route("/api/whatif", methods=["POST"])
def api_whatif():
    models, _ = _ensure_models()
    best = models.get("XGBoost") or (list(models.values())[0] if models else None)
    if not best:
        return jsonify({"error": "No model"}), 404

    d = request.json
    base = {
        "Month": int(d.get("month", 6)),
        "Year": int(d.get("year", 2024)),
        "Category": d.get("category", "Electronics"),
        "Sub-Category": d.get("sub_category", "Laptop"),
        "Region": d.get("region", "North"),
        "Segment": d.get("segment", "Consumer"),
        "Discount": float(d.get("discount", 0.1)),
        "Price": float(d.get("price", 100)),
        "Lag_1": float(d.get("lag_1", 50)),
        "Rolling_Mean": float(d.get("rolling_mean", 55)),
    }

    base_df = pd.DataFrame([base])
    base_pred = float(best.predict(base_df)[0])

    # Price sensitivity
    price_scenarios = []
    for mult in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]:
        row = base.copy()
        row["Price"] = base["Price"] * mult
        df_s = pd.DataFrame([row])
        p = float(best.predict(df_s)[0])
        price_scenarios.append({"label": f"{int((mult - 1) * 100):+d}%", "price": round(row["Price"], 2), "demand": round(p, 1)})

    # Discount sensitivity
    disc_scenarios = []
    for disc in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:
        row = base.copy()
        row["Discount"] = disc
        df_s = pd.DataFrame([row])
        p = float(best.predict(df_s)[0])
        disc_scenarios.append({"discount": disc, "demand": round(p, 1)})

    # Month sensitivity
    month_scenarios = []
    for m in range(1, 13):
        row = base.copy()
        row["Month"] = m
        df_s = pd.DataFrame([row])
        p = float(best.predict(df_s)[0])
        month_scenarios.append({"month": m, "demand": round(p, 1)})

    return jsonify({
        "base_demand": round(base_pred, 1),
        "price_sensitivity": price_scenarios,
        "discount_sensitivity": disc_scenarios,
        "month_sensitivity": month_scenarios,
    })


# ---------------------------------------------------------------------------
# API: Alerts
# ---------------------------------------------------------------------------
@app.route("/api/alerts")
def api_alerts():
    df = _load_data()
    if df.empty:
        return jsonify({"alerts": []})

    mean_q = df["Quantity"].mean()
    std_q = df["Quantity"].std()

    alerts = []

    # Category-level alerts
    for cat in df["Category"].unique():
        cat_data = df[df["Category"] == cat]
        cat_mean = cat_data["Quantity"].mean()
        recent_cat = cat_data.tail(100)
        recent_mean = recent_cat["Quantity"].mean()

        if recent_mean > cat_mean * 1.3:
            alerts.append({"type": "critical", "icon": "🚨", "title": f"High Demand Surge — {cat}", "message": f"Recent demand ({recent_mean:.0f}) is {((recent_mean / cat_mean - 1) * 100):.0f}% above average ({cat_mean:.0f}).", "category": str(cat)})
        elif recent_mean > cat_mean * 1.15:
            alerts.append({"type": "warning", "icon": "⚠️", "title": f"Rising Demand — {cat}", "message": f"Demand trending upward. Recent avg: {recent_mean:.0f} vs historical: {cat_mean:.0f}.", "category": str(cat)})

    # Regional alerts
    for reg in df["Region"].unique():
        reg_data = df[df["Region"] == reg]
        reg_mean = reg_data["Quantity"].mean()
        recent_reg = reg_data.tail(80)
        recent_mean = recent_reg["Quantity"].mean()

        if recent_mean > reg_mean * 1.25:
            alerts.append({"type": "warning", "icon": "📈", "title": f"Spike in {reg} Region", "message": f"Demand in {reg} region surged to {recent_mean:.0f} (avg: {reg_mean:.0f}).", "region": str(reg)})

    # Inventory risk
    high_demand_cats = df.groupby("Category")["Quantity"].mean().nlargest(1)
    for cat, avg in high_demand_cats.items():
        if avg > 100:
            alerts.append({"type": "info", "icon": "📦", "title": f"Inventory Planning — {cat}", "message": f"Average demand of {avg:.0f} units suggests proactive stock replenishment.", "category": str(cat)})

    # Discount abuse detection
    high_disc = df[df["Discount"] > 0.3]
    if len(high_disc) > len(df) * 0.1:
        alerts.append({"type": "warning", "icon": "💰", "title": "Excessive Discounting Detected", "message": f"{len(high_disc)} transactions ({len(high_disc)/len(df)*100:.1f}%) have discounts above 30%."})

    return jsonify({"alerts": alerts, "total": len(alerts)})


# ---------------------------------------------------------------------------
# API: Model Monitoring
# ---------------------------------------------------------------------------
@app.route("/api/monitor")
def api_monitor():
    _, results = _ensure_models()
    if not results:
        return jsonify({"error": "No models"}), 404

    df = _load_data()
    models, _ = _ensure_models()

    monitoring = []
    for name, model in models.items():
        try:
            X = df.drop("Quantity", axis=1)
            y_true = df["Quantity"]
            y_pred = model.predict(X)
            current_r2 = r2_score(y_true, y_pred)
            current_mae = mean_absolute_error(y_true, y_pred)
            current_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            original_r2 = results[name]["R2"]
            drift = current_r2 - original_r2
            status = "healthy" if abs(drift) < 0.02 else ("degraded" if drift < -0.02 else "improved")
            monitoring.append({
                "name": name,
                "original_r2": round(original_r2, 4),
                "current_r2": round(current_r2, 4),
                "drift": round(drift, 4),
                "mae": round(current_mae, 4),
                "rmse": round(current_rmse, 4),
                "status": status,
            })
        except Exception:
            monitoring.append({"name": name, "status": "error", "error": traceback.format_exc()})

    return jsonify({"monitoring": monitoring})


# ---------------------------------------------------------------------------
# API: Retrain
# ---------------------------------------------------------------------------
@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    global _models_cache, _results_cache
    try:
        old_results = dict(_results_cache) if _results_cache else {}
        os.system("python train_models.py")
        _models_cache, _results_cache = _load_models()
        new_results = _results_cache

        comparison = []
        for name in new_results:
            old_r2 = old_results.get(name, {}).get("R2", 0)
            new_r2 = new_results[name]["R2"]
            comparison.append({
                "name": name,
                "old_r2": round(old_r2, 4),
                "new_r2": round(new_r2, 4),
                "improvement": round((new_r2 - old_r2) * 100, 2),
            })

        return jsonify({"status": "success", "comparison": comparison})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ---------------------------------------------------------------------------
# API: Upload CSV
# ---------------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "Only CSV files accepted"}), 400

    new_df = pd.read_csv(f)
    required = ["Month", "Year", "Category", "Sub-Category", "Region", "Segment", "Discount", "Price", "Quantity", "Lag_1", "Rolling_Mean"]
    missing = [c for c in required if c not in new_df.columns]
    if missing:
        return jsonify({"error": f"Missing columns: {', '.join(missing)}", "columns_found": list(new_df.columns)}), 400

    # Load existing dataset
    old_df = _load_data()
    old_count = len(old_df)

    if not old_df.empty:
        # Append new data to existing dataset
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
        # Remove exact duplicate rows (keep first occurrence)
        combined_df = combined_df.drop_duplicates(keep="first")
    else:
        combined_df = new_df

    new_count = len(combined_df)
    rows_added = new_count - old_count

    # Save the merged dataset
    combined_df.to_csv(DATA_PATH, index=False)

    return jsonify({
        "status": "success",
        "rows_uploaded": len(new_df),
        "rows_added": rows_added,
        "duplicates_skipped": len(new_df) - rows_added,
        "total_rows": new_count,
        "previous_rows": old_count,
        "columns": list(combined_df.columns),
        "preview": combined_df.tail(5).to_dict("records"),
    })


# ---------------------------------------------------------------------------
# API: Data preview (for upload page)
# ---------------------------------------------------------------------------
@app.route("/api/data/preview")
def api_data_preview():
    df = _load_data()
    if df.empty:
        return jsonify({"error": "No data"}), 404
    return jsonify({
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "preview": df.head(10).to_dict("records"),
        "shape": list(df.shape),
    })


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n[*] AI Retail Forecasting Server starting...")
    print("    Open  http://localhost:5000  in your browser\n")
    _ensure_models()
    app.run(debug=True, port=5000, host="0.0.0.0")
