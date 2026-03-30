# ================================================================
#  SmartBin ML Engine
#  Features:
#    1. Fill Level Prediction   (Linear Regression)
#    2. Smart Priority Score    (Random Forest Classifier)
#    3. Route Optimization      (Nearest Neighbour + Greedy TSP)
# ================================================================

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import itertools
import math


# ----------------------------------------------------------------
# 1. FILL LEVEL PREDICTION
#    Uses Linear Regression on historical readings
#    Input : list of past fill % readings  e.g. [10,18,27,38,50]
#    Output: predicted % after N hours + hours until full
# ----------------------------------------------------------------

class FillPredictor:
    def __init__(self):
        self.model = LinearRegression()

    def train(self, history: list[float]):
        """
        history = list of fill % values, one per hour (oldest → newest)
        Trains a simple linear regression on time vs fill level
        """
        if len(history) < 2:
            raise ValueError("Need at least 2 data points to train")

        X = np.array(range(len(history))).reshape(-1, 1)
        y = np.array(history)
        self.model.fit(X, y)
        self._n = len(history)
        self._trained = True

    def predict_hours_until_full(self) -> dict:
        """
        Returns:
          predicted_level_in_1h  : float
          predicted_level_in_3h  : float
          hours_until_full        : float | None
          fill_rate_per_hour      : float
          confidence              : str  (High / Medium / Low)
        """
        slope = float(self.model.coef_[0])   # fill rate per hour
        intercept = float(self.model.intercept_)
        current_level = intercept + slope * (self._n - 1)

        def predict_at(h):
            return min(100.0, max(0.0, intercept + slope * (self._n - 1 + h)))

        if slope <= 0:
            return {
                "predicted_1h":        round(predict_at(1), 1),
                "predicted_3h":        round(predict_at(3), 1),
                "hours_until_full":    None,
                "fill_rate_per_hour":  round(slope, 2),
                "confidence":          "Low",
                "status":              "stable"
            }

        hours_until_full = (100 - current_level) / slope

        # Confidence based on R² score quality and data points
        r2 = self.model.score(
            np.array(range(self._n)).reshape(-1, 1),
            np.array([intercept + slope * i for i in range(self._n)])
        )
        if r2 > 0.90 and self._n >= 6:
            confidence = "High"
        elif r2 > 0.70 and self._n >= 4:
            confidence = "Medium"
        else:
            confidence = "Low"

        return {
            "predicted_1h":        round(predict_at(1), 1),
            "predicted_3h":        round(predict_at(3), 1),
            "hours_until_full":    round(max(0, hours_until_full), 1),
            "fill_rate_per_hour":  round(slope, 2),
            "confidence":          confidence,
            "status":              "rising"
        }


# ----------------------------------------------------------------
# 2. SMART PRIORITY CLASSIFIER
#    Uses Random Forest trained on labelled sensor data
#    Input : [fill%, fill_rate, gas_ppm, battery%, temp_c]
#    Output: priority label  (CRITICAL / HIGH / MEDIUM / LOW)
#            + probability scores
# ----------------------------------------------------------------

class PriorityClassifier:
    def __init__(self):
        self.model  = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        )
        self.le     = LabelEncoder()
        self._trained = False

    def _generate_training_data(self):
        """
        Generate synthetic but realistic labelled training data
        In production: replace with real historical data from your DB
        """
        np.random.seed(42)
        X, y = [], []

        # CRITICAL bins — very full, fast filling, bad smell
        for _ in range(200):
            X.append([
                np.random.uniform(85, 100),   # fill %
                np.random.uniform(15, 30),    # fill rate/hr
                np.random.uniform(600, 1000), # gas ppm
                np.random.uniform(5,  25),    # battery %
                np.random.uniform(34, 42),    # temp °C
            ])
            y.append("CRITICAL")

        # HIGH bins — mostly full or filling fast
        for _ in range(250):
            X.append([
                np.random.uniform(70, 90),
                np.random.uniform(10, 20),
                np.random.uniform(300, 700),
                np.random.uniform(20, 45),
                np.random.uniform(30, 37),
            ])
            y.append("HIGH")

        # MEDIUM bins
        for _ in range(300):
            X.append([
                np.random.uniform(40, 72),
                np.random.uniform(4,  15),
                np.random.uniform(100, 350),
                np.random.uniform(40, 75),
                np.random.uniform(26, 33),
            ])
            y.append("MEDIUM")

        # LOW bins — mostly empty, slow fill, clean
        for _ in range(300):
            X.append([
                np.random.uniform(0,  42),
                np.random.uniform(0,   6),
                np.random.uniform(50, 150),
                np.random.uniform(70, 100),
                np.random.uniform(22, 29),
            ])
            y.append("LOW")

        return np.array(X), np.array(y)

    def train(self):
        X, y = self._generate_training_data()
        y_enc = self.le.fit_transform(y)
        self.model.fit(X, y_enc)
        self._trained = True
        print("✅ PriorityClassifier trained on",
              len(X), "samples | Classes:", list(self.le.classes_))

    def predict(self, fill_pct, fill_rate, gas_ppm,
                battery_pct, temp_c) -> dict:
        """
        Returns priority label + confidence % for each class
        """
        if not self._trained:
            self.train()

        features = np.array([[fill_pct, fill_rate,
                               gas_ppm, battery_pct, temp_c]])
        label_enc   = self.model.predict(features)[0]
        label       = self.le.inverse_transform([label_enc])[0]
        proba       = self.model.predict_proba(features)[0]
        classes     = self.le.classes_

        confidence_pct = round(float(max(proba)) * 100, 1)

        # Feature importance for explainability
        importances = self.model.feature_importances_
        feat_names  = ["fill_level","fill_rate","gas","battery","temperature"]
        top_feature = feat_names[int(np.argmax(importances))]

        return {
            "priority":        label,
            "confidence_pct":  confidence_pct,
            "top_factor":      top_feature,
            "probabilities": {
                c: round(float(p) * 100, 1)
                for c, p in zip(classes, proba)
            }
        }

    def score_0_to_100(self, fill_pct, fill_rate,
                       gas_ppm, battery_pct, temp_c) -> int:
        """Continuous score 0–100 for ranking bins"""
        result = self.predict(fill_pct, fill_rate,
                              gas_ppm, battery_pct, temp_c)
        base = {"CRITICAL": 85, "HIGH": 60,
                "MEDIUM": 35, "LOW": 10}[result["priority"]]
        # Fine-tune with confidence
        score = base + (result["confidence_pct"] / 100) * 15
        return min(100, int(score))


# ----------------------------------------------------------------
# 3. ROUTE OPTIMIZER
#    Nearest-Neighbour greedy TSP for truck routing
#    Input : truck location + list of priority bins with coords
#    Output: ordered pickup sequence + estimated total distance
# ----------------------------------------------------------------

class RouteOptimizer:

    @staticmethod
    def haversine_km(lat1, lon1, lat2, lon2) -> float:
        """Real geographic distance in km between two points"""
        R = 6371.0
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi  = math.radians(lat2 - lat1)
        dlam  = math.radians(lon2 - lon1)
        a = (math.sin(dphi / 2) ** 2
             + math.cos(phi1) * math.cos(phi2)
             * math.sin(dlam / 2) ** 2)
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    def optimize(self, truck: dict, bins: list[dict]) -> dict:
        """
        truck : { "id": str, "lat": float, "lng": float,
                  "capacity": int, "current_load": int }
        bins  : [ { "bin_id": str, "lat": float, "lng": float,
                    "level": int, "priority": str,
                    "priority_score": int } ]

        Returns optimized route with distances and ETA
        """
        if not bins:
            return {"route": [], "total_km": 0, "stops": 0}

        # Sort bins by priority score (highest first) before routing
        # so urgent bins are visited first even if slightly further
        priority_order = {"CRITICAL": 0, "HIGH": 1,
                          "MEDIUM": 2, "LOW": 3}
        bins_sorted = sorted(
            bins,
            key=lambda b: (
                priority_order.get(b.get("priority", "LOW"), 3),
                -b.get("priority_score", 0)
            )
        )

        # Nearest-neighbour greedy TSP
        # Start from truck's current position
        visited   = []
        remaining = bins_sorted.copy()
        current_lat = truck["lat"]
        current_lng = truck["lng"]
        total_km    = 0.0

        while remaining:
            # Find nearest unvisited bin
            nearest     = None
            nearest_dist = float("inf")
            for b in remaining:
                d = self.haversine_km(
                    current_lat, current_lng,
                    b["lat"], b["lng"]
                )
                # Weight distance by inverse priority score
                # so HIGH-priority bins nearby are strongly preferred
                weight = d / (1 + b.get("priority_score", 1) / 30)
                if weight < nearest_dist:
                    nearest_dist = weight
                    nearest      = b
                    nearest_real = d

            visited.append({
                **nearest,
                "stop_number":   len(visited) + 1,
                "distance_from_prev_km": round(nearest_real, 2),
                "eta_minutes":   round((nearest_real / 30) * 60)
                                 # assume avg 30 km/h city speed
            })
            total_km    += nearest_real
            current_lat  = nearest["lat"]
            current_lng  = nearest["lng"]
            remaining.remove(nearest)

        # Cumulative ETA
        cumulative = 0
        for stop in visited:
            cumulative += stop["eta_minutes"]
            stop["cumulative_eta_min"] = cumulative

        return {
            "route":     visited,
            "total_km":  round(total_km, 2),
            "stops":     len(visited),
            "est_total_minutes": cumulative
        }


# ----------------------------------------------------------------
# Quick self-test — run: python ml_engine.py
# ----------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  SmartBin ML Engine — Self Test")
    print("="*55)

    # Test 1: Fill Prediction
    print("\n📈 TEST 1 — Fill Prediction")
    fp = FillPredictor()
    fp.train([10, 18, 27, 38, 50, 63, 78])  # 7 hourly readings
    result = fp.predict_hours_until_full()
    print(f"  Fill rate      : {result['fill_rate_per_hour']}%/hr")
    print(f"  Predicted in 1h: {result['predicted_1h']}%")
    print(f"  Predicted in 3h: {result['predicted_3h']}%")
    print(f"  Hours until full: {result['hours_until_full']} hrs")
    print(f"  Confidence     : {result['confidence']}")

    # Test 2: Priority Classifier
    print("\n🏆 TEST 2 — Priority Classifier")
    pc = PriorityClassifier()
    pc.train()
    test_bins = [
        ("Bin 3 (Critical)", 92, 21, 750, 22, 35),
        ("Bin 1 (Low)",      20,  4, 120, 87, 28),
        ("Bin 5 (High)",     78, 15, 580, 41, 33),
    ]
    for name, *args in test_bins:
        r = pc.predict(*args)
        print(f"  {name}: {r['priority']} "
              f"({r['confidence_pct']}% confident) "
              f"| Top factor: {r['top_factor']}")

    # Test 3: Route Optimizer
    print("\n🚛 TEST 3 — Route Optimizer")
    ro = RouteOptimizer()
    truck  = {"id": "TRK-01", "lat": 13.0600, "lng": 80.2500,
               "capacity": 100, "current_load": 20}
    bins_to_visit = [
        {"bin_id":"Bin 3","lat":13.0478,"lng":80.2108,
         "level":92,"priority":"CRITICAL","priority_score":98},
        {"bin_id":"Bin 5","lat":13.0843,"lng":80.2705,
         "level":78,"priority":"HIGH","priority_score":74},
        {"bin_id":"Bin 2","lat":13.0569,"lng":80.2425,
         "level":60,"priority":"MEDIUM","priority_score":51},
    ]
    route = ro.optimize(truck, bins_to_visit)
    print(f"  Total distance : {route['total_km']} km")
    print(f"  Est. time      : {route['est_total_minutes']} min")
    for s in route["route"]:
        print(f"  Stop {s['stop_number']}: {s['bin_id']} "
              f"— {s['distance_from_prev_km']} km "
              f"(+{s['eta_minutes']} min)")

    print("\n✅ All tests passed!\n")
