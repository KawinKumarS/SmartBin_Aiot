# ================================================================
#  SmartBin Flask API
#  Run: python app.py
#  Base URL: http://localhost:5000
#
#  Endpoints:
#    POST /api/predict/fill        → Fill level prediction
#    POST /api/predict/priority    → ML priority classification
#    POST /api/optimize/route      → Route optimization
#    POST /api/analyze/bin         → Full analysis for one bin
#    GET  /api/health              → Health check
# ================================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import traceback
import sys
import os

# Add models folder to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))
from ml_engine import FillPredictor, PriorityClassifier, RouteOptimizer

app = Flask(__name__)
CORS(app)   # Allow dashboard HTML to call this API

# ── Initialise & train models once at startup ──────────────────
print("\n🤖 Training ML models...")
priority_clf = PriorityClassifier()
priority_clf.train()
route_opt    = RouteOptimizer()
print("✅ Models ready\n")


# ----------------------------------------------------------------
# HELPER — standard JSON response
# ----------------------------------------------------------------
def ok(data):
    return jsonify({"status": "success", "data": data})

def err(msg, code=400):
    return jsonify({"status": "error", "message": str(msg)}), code


# ----------------------------------------------------------------
# GET /api/health
# ----------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health():
    return ok({"message": "SmartBin ML API is running ✅",
               "models":  ["FillPredictor",
                           "PriorityClassifier",
                           "RouteOptimizer"]})


# ----------------------------------------------------------------
# POST /api/predict/fill
#
# Body (JSON):
# {
#   "history": [10, 18, 27, 38, 50, 63, 78]   ← hourly readings
# }
#
# Response:
# {
#   "predicted_1h": 89.2,
#   "predicted_3h": 100.0,
#   "hours_until_full": 1.7,
#   "fill_rate_per_hour": 10.8,
#   "confidence": "High",
#   "status": "rising"
# }
# ----------------------------------------------------------------
@app.route("/api/predict/fill", methods=["POST"])
def predict_fill():
    try:
        body    = request.get_json()
        history = body.get("history", [])

        if not history or len(history) < 2:
            return err("Need at least 2 historical readings")

        fp = FillPredictor()
        fp.train(history)
        result = fp.predict_hours_until_full()
        return ok(result)

    except Exception as e:
        traceback.print_exc()
        return err(str(e), 500)


# ----------------------------------------------------------------
# POST /api/predict/priority
#
# Body (JSON):
# {
#   "fill_pct":    92,
#   "fill_rate":   21,
#   "gas_ppm":    750,
#   "battery_pct": 22,
#   "temp_c":      35
# }
#
# Response:
# {
#   "priority":       "CRITICAL",
#   "confidence_pct": 94.2,
#   "score":          97,
#   "top_factor":     "fill_level",
#   "probabilities":  { "CRITICAL":94.2, "HIGH":4.1, ... }
# }
# ----------------------------------------------------------------
@app.route("/api/predict/priority", methods=["POST"])
def predict_priority():
    try:
        body = request.get_json()

        required = ["fill_pct", "fill_rate",
                    "gas_ppm", "battery_pct", "temp_c"]
        for field in required:
            if field not in body:
                return err(f"Missing field: {field}")

        result = priority_clf.predict(
            fill_pct     = float(body["fill_pct"]),
            fill_rate    = float(body["fill_rate"]),
            gas_ppm      = float(body["gas_ppm"]),
            battery_pct  = float(body["battery_pct"]),
            temp_c       = float(body["temp_c"])
        )
        result["score"] = priority_clf.score_0_to_100(
            float(body["fill_pct"]),
            float(body["fill_rate"]),
            float(body["gas_ppm"]),
            float(body["battery_pct"]),
            float(body["temp_c"])
        )
        return ok(result)

    except Exception as e:
        traceback.print_exc()
        return err(str(e), 500)


# ----------------------------------------------------------------
# POST /api/optimize/route
#
# Body (JSON):
# {
#   "truck": {
#     "id": "TRK-01",
#     "lat": 13.0600, "lng": 80.2500,
#     "capacity": 100, "current_load": 20
#   },
#   "bins": [
#     { "bin_id":"Bin 3","lat":13.0478,"lng":80.2108,
#       "level":92,"priority":"CRITICAL","priority_score":98 },
#     ...
#   ]
# }
#
# Response:
# {
#   "route": [
#     { "bin_id":"Bin 3","stop_number":1,
#       "distance_from_prev_km":2.3,"eta_minutes":5, ... }
#   ],
#   "total_km": 8.4,
#   "stops": 3,
#   "est_total_minutes": 22
# }
# ----------------------------------------------------------------
@app.route("/api/optimize/route", methods=["POST"])
def optimize_route():
    try:
        body  = request.get_json()
        truck = body.get("truck")
        bins  = body.get("bins", [])

        if not truck:
            return err("Missing truck data")
        if not bins:
            return err("No bins provided for routing")

        result = route_opt.optimize(truck, bins)
        return ok(result)

    except Exception as e:
        traceback.print_exc()
        return err(str(e), 500)


# ----------------------------------------------------------------
# POST /api/analyze/bin
#
# Full analysis for a single bin — calls all 3 ML models
#
# Body (JSON):
# {
#   "bin_id":      "Bin 3",
#   "level":        92,
#   "temp":         35,
#   "humidity":     85,
#   "gas":         750,
#   "battery":      22,
#   "history":     [45, 55, 67, 75, 82, 88, 92]
# }
# ----------------------------------------------------------------
@app.route("/api/analyze/bin", methods=["POST"])
def analyze_bin():
    try:
        body = request.get_json()

        # ── Fill Prediction ──
        history = body.get("history", [])
        fill_result = None
        if len(history) >= 2:
            fp = FillPredictor()
            fp.train(history)
            fill_result = fp.predict_hours_until_full()
            fill_rate = fill_result["fill_rate_per_hour"]
        else:
            # Fallback: estimate rate from last two readings
            level = float(body.get("level", 50))
            fill_rate = max(0, level - history[-1]) if history else 5.0

        # ── Priority Classification ──
        priority_result = priority_clf.predict(
            fill_pct     = float(body.get("level",   50)),
            fill_rate    = float(fill_rate),
            gas_ppm      = float(body.get("gas",    200)),
            battery_pct  = float(body.get("battery", 80)),
            temp_c       = float(body.get("temp",    28))
        )
        priority_result["score"] = priority_clf.score_0_to_100(
            float(body.get("level",   50)),
            float(fill_rate),
            float(body.get("gas",    200)),
            float(body.get("battery", 80)),
            float(body.get("temp",    28))
        )

        return ok({
            "bin_id":     body.get("bin_id", "Unknown"),
            "fill":       fill_result,
            "priority":   priority_result,
        })

    except Exception as e:
        traceback.print_exc()
        return err(str(e), 500)


# ----------------------------------------------------------------
# Run server
# ----------------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Starting SmartBin ML API on http://localhost:5000")
    print("📋 Endpoints:")
    print("   GET  /api/health")
    print("   POST /api/predict/fill")
    print("   POST /api/predict/priority")
    print("   POST /api/optimize/route")
    print("   POST /api/analyze/bin\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
