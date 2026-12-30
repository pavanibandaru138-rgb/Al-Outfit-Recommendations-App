"""
AI Outfit Recommendations App (Streamlit)
----------------------------------------
A local, zero-API-key outfit recommendation studio powered by scikit-learn
TF-IDF cosine similarity, weather warmth matching, and color-harmony scoring.
"""

import json
import pandas as pd
import streamlit as st

from data_generator import DATA_PATH, load_wardrobe
from recommender import OutfitRecommender

st.set_page_config(
    page_title="AI Outfit Recommender",
    page_icon="🧥",
    layout="wide",
)


def init_state() -> None:
    """Initialize session state with the wardrobe dataset."""
    if "wardrobe" not in st.session_state:
        st.session_state.wardrobe = load_wardrobe()


def main() -> None:
    init_state()
    wardrobe: pd.DataFrame = st.session_state.wardrobe

    st.title("🧥 AI Outfit Recommender")
    st.caption("Local ML styling assistant using TF-IDF similarity, weather warmth fit, and color harmony.")

    # Sidebar controls
    with st.sidebar:
        st.header("Styling Preferences")
        occasion = st.selectbox(
            "Occasion",
            ["Smart Casual", "Formal", "Casual", "Streetwear", "Athleisure"],
        )
        weather = st.selectbox(
            "Weather",
            ["Mild", "Hot", "Warm", "Cool", "Cold"],
        )
        preferred_color = st.selectbox(
            "Preferred Color Accent",
            ["Any", "Black", "White", "Navy", "Grey", "Charcoal", "Beige", "Cream", "Brown", "Green", "Burgundy"],
        )
        style_notes = st.text_input(
            "Style Keywords (optional)",
            placeholder="e.g., minimalist, tailored, breathable, layered",
        )
        include_outerwear = st.checkbox("Include Outerwear", value=True)
        include_accessory = st.checkbox("Include Accessory", value=True)
        top_k = st.slider("Number of Outfits", min_value=1, max_value=5, value=3)

        st.divider()
        st.metric("Wardrobe Items", len(wardrobe))

    tab_recs, tab_wardrobe, tab_add = st.tabs(["✨ Recommendations", "🗄️ Wardrobe Explorer", "➕ Add Item"])

    with tab_recs:
        recommender = OutfitRecommender(wardrobe)
        outfits = recommender.recommend_outfits(
            occasion=occasion,
            weather=weather,
            style_notes=style_notes,
            preferred_color=preferred_color,
            include_outerwear=include_outerwear,
            include_accessory=include_accessory,
            top_k=top_k,
        )

        if not outfits:
            st.warning("Not enough wardrobe items to assemble an outfit. Add more items in the 'Add Item' tab.")
        else:
            export_payload = []
            for idx, rec in enumerate(outfits, start=1):
                with st.container(border=True):
                    header_cols = st.columns([3, 1, 1, 1])
                    header_cols[0].subheader(f"Outfit #{idx} — Match Score: {rec.total_score:.2f}")
                    header_cols[1].metric("Style Sim", f"{rec.similarity_score:.2f}")
                    header_cols[2].metric("Weather Fit", f"{rec.weather_score:.2f}")
                    header_cols[3].metric("Color Harmony", f"{rec.harmony_score:.2f}")

                    st.write(rec.rationale)

                    item_cols = st.columns(len(rec.items))
                    outfit_dict = {"rank": idx, "score": rec.total_score, "items": {}}
                    for col, (cat, row) in zip(item_cols, rec.items.items()):
                        col.markdown(f"**{cat}**")
                        col.write(row["name"])
                        col.caption(f"{row['color']} · {row['occasion']} · Warmth {row['warmth']}/5")
                        outfit_dict["items"][cat] = {
                            "item_id": row["item_id"],
                            "name": row["name"],
                            "color": row["color"],
                        }
                    export_payload.append(outfit_dict)

            st.download_button(
                label="⬇️ Download Recommendations (JSON)",
                data=json.dumps(export_payload, indent=2),
                file_name="outfit_recommendations.json",
                mime="application/json",
            )

    with tab_wardrobe:
        col_f1, col_f2 = st.columns(2)
        cat_filter = col_f1.multiselect(
            "Filter by Category",
            options=sorted(wardrobe["category"].unique().tolist()),
        )
        occ_filter = col_f2.multiselect(
            "Filter by Occasion",
            options=sorted(wardrobe["occasion"].unique().tolist()),
        )

        filtered = wardrobe.copy()
        if cat_filter:
            filtered = filtered[filtered["category"].isin(cat_filter)]
        if occ_filter:
            filtered = filtered[filtered["occasion"].isin(occ_filter)]

        st.dataframe(filtered, use_container_width=True, hide_index=True)

    with tab_add:
        st.subheader("Add a New Garment to Your Session Wardrobe")
        with st.form("add_item_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            name = c1.text_input("Item Name", placeholder="e.g., Forest Green Overshirt")
            category = c2.selectbox("Category", ["Top", "Bottom", "Outerwear", "Footwear", "Accessory"])
            color = c3.text_input("Color", value="Green")

            c4, c5, c6 = st.columns(3)
            occasion = c4.selectbox("Occasion", ["Casual", "Smart Casual", "Formal", "Streetwear", "Athleisure"])
            weather = c5.selectbox("Weather", ["Hot", "Warm", "Mild", "Cool", "Cold"])
            warmth = c6.slider("Warmth Level", min_value=1, max_value=5, value=3)

            tags = st.text_input("Tags", placeholder="e.g., brushed cotton layering autumn")
            submitted = st.form_submit_button("Add to Wardrobe")

            if submitted:
                if not name.strip():
                    st.error("Please enter an item name.")
                else:
                    new_id = f"W{len(wardrobe) + 1:02d}"
                    new_row = pd.DataFrame(
                        [{
                            "item_id": new_id,
                            "name": name.strip(),
                            "category": category,
                            "color": color.strip().title() or "Black",
                            "occasion": occasion,
                            "weather": weather,
                            "warmth": int(warmth),
                            "tags": tags.strip(),
                        }]
                    )
                    st.session_state.wardrobe = pd.concat([wardrobe, new_row], ignore_index=True)
                    st.success(f"Added **{name}** ({category}) to your wardrobe!")

        if st.button("Save Session Wardrobe to CSV"):
            st.session_state.wardrobe.to_csv(DATA_PATH, index=False)
            st.info(f"Saved to `{DATA_PATH}`.")


if __name__ == "__main__":
    main()
