import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, text

def make_label(row):
    name  = (row["track_name"]  or "")[:40]
    artist= (row["artist_name"] or "")[:30]
    genre = (row["genre"]       or "")[:20]
    return f"{name} — {artist} · {genre}"

st.set_page_config(page_title="Song Recommender", layout="wide")
st.title("🔎 Song Recommender")

@st.cache_resource
def get_engine():
    return create_engine(st.secrets["postgres_url"], future=True)

engine = get_engine()

search_query = st.text_input("Search for a song")

if search_query:
    with engine.begin() as conn:
        results = pd.read_sql(
            text("""SELECT track_id, track_name, artist_name, genre, year
                    FROM metadata
                    WHERE track_name ILIKE :pattern
                    LIMIT 50"""),
            conn,
            params={"pattern": f"%{search_query}%"},
        )

    if results.empty:
        st.warning("No songs found.")
    else:
        # Options are STABLE primitive values (track_id strings)
        option_ids = results["track_id"].tolist()

        # Pretty labels for each track_id
        label_map = {
            r["track_id"]: make_label(r)
            for _, r in results.iterrows()
        }

        # Compute default index from previous selection (if still present)
        prev_id = st.session_state.get("track_choice_id")
        if prev_id in option_ids:
            default_index = option_ids.index(prev_id)
        else:
            default_index = None  # no preselection

        selected_id = st.selectbox(
            "Choose a track",
            option_ids,
            index=default_index,
            key="track_choice_id",  # stores just the track_id
            format_func=lambda tid: label_map.get(tid, tid),
            placeholder="Type to search songs…",
            help="Start typing to filter by title/artist/genre",
        )

        if selected_id:
            st.success(f"✅ Selected track: {selected_id}")
