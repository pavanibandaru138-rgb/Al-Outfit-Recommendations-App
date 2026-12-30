"""Synthetic wardrobe dataset generator and loader for the AI Outfit Recommender."""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "wardrobe.csv"


def load_wardrobe(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the wardrobe CSV dataset, generating a fallback synthetic set if missing."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = generate_synthetic_wardrobe()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)

    df["warmth"] = pd.to_numeric(df["warmth"], errors="coerce").fillna(3).astype(int)
    df["tags"] = df["tags"].fillna("").astype(str)
    return df


def generate_synthetic_wardrobe(n_extra: int = 0, seed: int = 42) -> pd.DataFrame:
    """Generate additional synthetic wardrobe items for experimentation."""
    rng = np.random.default_rng(seed)
    categories = ["Top", "Bottom", "Outerwear", "Footwear", "Accessory"]
    colors = ["Black", "White", "Navy", "Grey", "Beige", "Olive", "Brown", "Burgundy"]
    occasions = ["Casual", "Smart Casual", "Formal", "Streetwear", "Athleisure"]
    weather_map = {"Cold": 5, "Cool": 4, "Mild": 3, "Warm": 2, "Hot": 1}

    rows = []
    for i in range(n_extra):
        cat = str(rng.choice(categories))
        color = str(rng.choice(colors))
        occ = str(rng.choice(occasions))
        weather = str(rng.choice(list(weather_map.keys())))
        warmth = int(np.clip(weather_map[weather] + rng.integers(-1, 2), 1, 5))
        rows.append(
            {
                "item_id": f"SYN{i+1:03d}",
                "name": f"{color} {occ} {cat} #{i+1}",
                "category": cat,
                "color": color,
                "occasion": occ,
                "weather": weather,
                "warmth": warmth,
                "tags": f"synthetic {occ.lower()} {color.lower()} {cat.lower()}",
            }
        )
    return pd.DataFrame(rows)
