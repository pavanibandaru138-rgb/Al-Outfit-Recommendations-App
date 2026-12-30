# AI Outfit Recommender

A local, zero-API-key outfit recommendation application built with Python, Streamlit, and scikit-learn. It assembles complete outfits from a wardrobe dataset using TF-IDF cosine similarity, weather warmth compatibility, and color-harmony scoring.

## Features

- **Context-Aware Outfit Assembly**: Generates ranked outfits tailored to occasion, weather, optional style keywords, and color preferences.
- **Transparent Scoring Breakdown**: Displays composite match scores alongside style similarity, weather fit, and color harmony metrics.
- **Interactive Wardrobe Explorer**: Filter items by category and occasion.
- **Custom Wardrobe Additions**: Add garments during a session and optionally persist changes back to CSV.
- **JSON Export**: Download recommended outfits for external use.

## Tech Stack

- **Python 3.11+**
- **Streamlit** — Interactive web UI
- **scikit-learn** — TF-IDF vectorization and cosine similarity
- **pandas & NumPy** — Data handling, scoring, and synthetic wardrobe generation

## Project Structure

```text
ai_outfit_recommender/
├── app.py              # Streamlit UI and session workflows
├── recommender.py      # TF-IDF similarity, weather fit, and color-harmony engine
├── data_generator.py   # Wardrobe CSV loader and synthetic item generator
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── data/
    └── wardrobe.csv    # Ready-to-run sample wardrobe dataset (36 items)
```

## Setup & Run

```bash
cd ai_outfit_recommender
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
