import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from collections import defaultdict

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AFCON Match Predictor",
    description="Predict African Cup of Nations match outcomes using historical data.",
    version="1.0.0"
)

# ── Load & prepare data ───────────────────────────────────────────────────────
print("⏳ Loading data and training model...")

afcon_data = pd.read_csv("afcon_country_matches_2000-2025.csv")
afcon_data = afcon_data[afcon_data["tournament"].str.contains("Africa", case=False, na=False)].copy()
afcon_data["date"] = pd.to_datetime(afcon_data["date"])
afcon_data["year"] = afcon_data["date"].dt.year

def get_result(row):
    if row["home_score"] > row["away_score"]:
        return "home_win"
    elif row["home_score"] < row["away_score"]:
        return "away_win"
    return "draw"

afcon_data["result"] = afcon_data.apply(get_result, axis=1)

# ── Encode teams ──────────────────────────────────────────────────────────────
all_teams = pd.concat([afcon_data["home_team"], afcon_data["away_team"]]).unique()
le = LabelEncoder()
le.fit(all_teams)
afcon_data["home_team_enc"] = le.transform(afcon_data["home_team"])
afcon_data["away_team_enc"] = le.transform(afcon_data["away_team"])

# ── Team stats ────────────────────────────────────────────────────────────────
def calculate_team_stats(data):
    stats = defaultdict(lambda: {"wins": 0, "draws": 0, "losses": 0,
                                  "goals_for": 0, "goals_against": 0, "matches": 0})
    for _, row in data.iterrows():
        home, away = row["home_team"], row["away_team"]
        stats[home]["matches"] += 1
        stats[away]["matches"] += 1
        stats[home]["goals_for"] += row["home_score"]
        stats[home]["goals_against"] += row["away_score"]
        stats[away]["goals_for"] += row["away_score"]
        stats[away]["goals_against"] += row["home_score"]
        if row["result"] == "home_win":
            stats[home]["wins"] += 1
            stats[away]["losses"] += 1
        elif row["result"] == "away_win":
            stats[away]["wins"] += 1
            stats[home]["losses"] += 1
        else:
            stats[home]["draws"] += 1
            stats[away]["draws"] += 1
    return stats

team_stats = calculate_team_stats(afcon_data)

def get_team_strength(team):
    s = team_stats[team]
    return s["wins"] / s["matches"] if s["matches"] > 0 else 0.5

def get_goal_difference(team):
    s = team_stats[team]
    return (s["goals_for"] - s["goals_against"]) / s["matches"] if s["matches"] > 0 else 0

afcon_data["home_strength"]  = afcon_data["home_team"].apply(get_team_strength)
afcon_data["away_strength"]  = afcon_data["away_team"].apply(get_team_strength)
afcon_data["home_goal_diff"] = afcon_data["home_team"].apply(get_goal_difference)
afcon_data["away_goal_diff"] = afcon_data["away_team"].apply(get_goal_difference)

# ── Train model ───────────────────────────────────────────────────────────────
features = ["home_team_enc", "away_team_enc", "year",
            "home_strength", "away_strength", "home_goal_diff", "away_goal_diff"]

train = afcon_data[afcon_data["year"] < 2022].copy()
test  = afcon_data[afcon_data["year"] >= 2022].copy()

model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=10)
model.fit(train[features], train["result"])

acc = accuracy_score(test["result"], model.predict(test[features]))
print(f"✅ Model ready — Test accuracy: {acc*100:.2f}%")

known_teams = sorted(le.classes_.tolist())

# ── Schemas ───────────────────────────────────────────────────────────────────
class MatchRequest(BaseModel):
    team1: str
    team2: str
    year: int = 2025

    class Config:
        json_schema_extra = {
            "example": {"team1": "Morocco", "team2": "Nigeria", "year": 2025}
        }

# ── Prediction helper ─────────────────────────────────────────────────────────
def predict_match(team1: str, team2: str, year: int):
    t1_enc = le.transform([team1])[0]
    t2_enc = le.transform([team2])[0]
    X = pd.DataFrame([[t1_enc, t2_enc, year,
                        get_team_strength(team1), get_team_strength(team2),
                        get_goal_difference(team1), get_goal_difference(team2)]],
                     columns=features)
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    return pred, {c: round(float(p), 3) for c, p in zip(classes, proba)}

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "🏆 AFCON Match Predictor API",
        "usage": "POST /predict with {team1, team2, year}",
        "docs": "Visit /docs for interactive UI"
    }

@app.get("/teams")
def list_teams():
    """Return all available teams."""
    return {"teams": known_teams, "total": len(known_teams)}

@app.post("/predict")
def predict(req: MatchRequest):
    """Predict the outcome of a match between two AFCON teams."""
    for team in [req.team1, req.team2]:
        if team not in le.classes_:
            raise HTTPException(
                status_code=404,
                detail=f"Team '{team}' not found. Call GET /teams for the full list."
            )
    if req.team1 == req.team2:
        raise HTTPException(status_code=400, detail="team1 and team2 must be different.")

    prediction, probabilities = predict_match(req.team1, req.team2, req.year)

    result_label = {
        "home_win": f"{req.team1} wins",
        "away_win": f"{req.team2} wins",
        "draw":     "Draw"
    }.get(prediction, prediction)

    return {
        "match":       f"{req.team1} vs {req.team2}",
        "year":        req.year,
        "prediction":  result_label,
        "raw_result":  prediction,
        "probabilities": probabilities,
        "model_accuracy": f"{acc*100:.2f}%"
    }