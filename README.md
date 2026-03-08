# 🏆 AFCON Match Predictor

A machine learning API that predicts **Africa Cup of Nations (AFCON)** match outcomes using historical match data from 2000 to 2025.

## Overview

This project trains a **Random Forest classifier** on AFCON match data to predict the result of any match between two African national teams. The model is served via a **FastAPI** REST API with interactive documentation.

## Features

- Predict match outcomes: _home win_, _away win_, or _draw_
- Returns win probabilities for each outcome
- Lists all available teams from the dataset
- Trained on AFCON matches from 2000–2025 (test set: 2022+)
- Interactive API docs via Swagger UI (`/docs`)

## Project Structure

```
├── main.py                          # FastAPI app + model training
├── random_forest.py                 # Custom Random Forest implementation
├── afcon_country_matches_2000-2025.csv  # Historical match dataset
├── notebook.ipynb                   # Exploratory data analysis
├── pyproject.toml                   # Project dependencies
└── README.md
```

## Tech Stack

- **Python** 3.11+
- **FastAPI** — REST API framework
- **scikit-learn** — Random Forest classifier
- **pandas / numpy** — Data processing
- **uvicorn** — ASGI server
- **uv** — Package manager

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/afcon-predictor.git
cd afcon-predictor

# Install dependencies using uv
uv sync

# Or using pip
pip install -e .
```

## Running the API

```bash
uv run uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

Visit `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

## API Endpoints

### `GET /`

Returns a welcome message and usage info.

### `GET /teams`

Returns all available teams in the dataset.

```json
{
  "teams": ["Algeria", "Cameroon", "Morocco", ...],
  "total": 54
}
```

### `POST /predict`

Predicts the outcome of a match between two teams.

**Request body:**

```json
{
  "team1": "Morocco",
  "team2": "Nigeria",
  "year": 2025
}
```

**Response:**

```json
{
  "match": "Morocco vs Nigeria",
  "year": 2025,
  "prediction": "Morocco wins",
  "raw_result": "home_win",
  "probabilities": {
    "away_win": 0.21,
    "draw": 0.18,
    "home_win": 0.61
  },
  "model_accuracy": "62.50%"
}
```

## Model Details

The classifier uses the following features:

| Feature          | Description                   |
| ---------------- | ----------------------------- |
| `home_team_enc`  | Label-encoded home team       |
| `away_team_enc`  | Label-encoded away team       |
| `year`           | Match year                    |
| `home_strength`  | Home team win rate            |
| `away_strength`  | Away team win rate            |
| `home_goal_diff` | Home team avg goal difference |
| `away_goal_diff` | Away team avg goal difference |

- **Algorithm:** Random Forest (200 trees, max depth 10)
- **Train set:** Matches before 2022
- **Test set:** Matches from 2022 onwards

## Dataset

The dataset (`afcon_country_matches_2000-2025.csv`) contains AFCON international match results including home/away teams, scores, and tournament information from 2000 to 2025.
