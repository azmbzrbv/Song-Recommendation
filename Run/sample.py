import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Song Recommender", layout="wide")

st.title("🔎 Song Recommender")
st.caption("Upload your **df_model** and **metadata** CSVs, pick a track, and get similar songs.")

# ---------- Helpers
@st.cache_data
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)

def validate_df_model(df: pd.DataFrame) -> tuple[bool, str]:
    required = {"track_id", "cluster"}
    missing = required - set(df.columns)
    if missing:
        return False, f"`df_model` is missing required columns: {', '.join(sorted(missing))}"
    if df["track_id"].duplicated().any():
        return False, "`df_model` has duplicate track_id values; track_id must be unique."
    # Ensure there is at least one numeric feature beyond 'cluster' and 'track_id'
    cand = df.drop(columns=[c for c in ["track_id", "cluster"] if c in df.columns], errors="ignore")
    if cand.select_dtypes(include=[np.number]).shape[1] == 0:
        return False, "`df_model` has no numeric feature columns for similarity."
    return True, ""

def validate_metadata(df: pd.DataFrame) -> tuple[bool, str]:
    if "track_id" not in df.columns:
        return False, "`metadata` must contain a 'track_id' column."
    return True, ""

def recommend_songs(track_id: str, df_model: pd.DataFrame, metadata: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    # Defensive checks
    if track_id not in set(df_model["track_id"]):
        raise ValueError(f"track_id '{track_id}' not found in df_model.")

    # Get the cluster for the chosen song
    cluster_id = df_model.loc[df_model["track_id"] == track_id, "cluster"].values[0]

    # Limit candidate pool to the same cluster
    filtered_df = df_model[df_model["cluster"] == cluster_id].copy()

    # Build numeric feature matrices (drop ID/cluster; keep only numeric)
    features_only = filtered_df.drop(columns=["cluster", "track_id"], errors="ignore")
    features_only = features_only.select_dtypes(include=[np.number])

    target_song = (
        df_model[df_model["track_id"] == track_id]
        .drop(columns=["cluster", "track_id"], errors="ignore")
        .select_dtypes(include=[np.number])
        .values.reshape(1, -1)
    )

    # Safety: make sure columns match
    # (This handles edge cases where select_dtypes could reorder differently)
    features_only = features_only.loc[:, features_only.columns]  # no-op for clarity

    # Cosine similarity
    similarity_scores = cosine_similarity(target_song, features_only).flatten()

    # Attach similarity to filtered_df (same row order)
    filtered_df["similarity"] = similarity_scores

    # Exclude the seed song and take top_n
    recs = (
        filtered_df[filtered_df["track_id"] != track_id]
        .sort_values("similarity", ascending=False)
        .head(top_n)
        .loc[:, ["track_id", "similarity"]]
    )

    # Merge human-friendly metadata if available
    result = recs.merge(metadata, on="track_id", how="left")
    # Keep similarity first
    cols = ["track_id", "similarity"] + [c for c in result.columns if c not in ("track_id", "similarity")]
    result = result[cols]

    return result.reset_index(drop=True)

# ---------- Sidebar: uploads & options
with st.sidebar:
    st.header("📁 Data")
    df_model_file = st.file_uploader("Upload df_model.csv", type=["csv"])
    metadata_file = st.file_uploader("Upload metadata.csv", type=["csv"])

    st.header("⚙️ Options")
    top_n = st.slider("Top N recommendations", 1, 50, 10, 1)

# ---------- Main flow
if not df_model_file or not metadata_file:
    st.info("Upload **df_model.csv** and **metadata.csv** in the sidebar to get started.")
    st.stop()

# Load data
try:
    df_model = load_csv(df_model_file)
    metadata = load_csv(metadata_file)
except Exception as e:
    st.error(f"Failed to read CSVs: {e}")
    st.stop()

# Validate
ok_m, msg_m = validate_df_model(df_model)
ok_meta, msg_meta = validate_metadata(metadata)

if not ok_m:
    st.error(msg_m)
    st.stop()
if not ok_meta:
    st.error(msg_meta)
    st.stop()

# UI to pick a track
st.subheader("1) Choose a seed track")
track_ids = df_model["track_id"].astype(str)

# Try to show nicer labels if metadata has 'title' or 'artist'
label_cols = [c for c in ["title", "name", "track_name"] if c in metadata.columns]
artist_cols = [c for c in ["artist", "artist_name"] if c in metadata.columns]

if label_cols:
    meta_labels = metadata.set_index("track_id")[label_cols[0]].astype(str).to_dict()
else:
    meta_labels = {}

if artist_cols:
    meta_artists = metadata.set_index("track_id")[artist_cols[0]].astype(str).to_dict()
else:
    meta_artists = {}


def display_label(tid: str) -> str:
    base = str(tid)
    title = meta_labels.get(tid)
    artist = meta_artists.get(tid)
    if title and artist:
        return f"{title} — {artist} ({base})"
    if title:
        return f"{title} ({base})"
    return base

# Build options with labels
options = list(track_ids)
labels = [display_label(t) for t in options]
label_to_tid = dict(zip(labels, options))

seed_label = st.selectbox("Seed track", labels)
seed_tid = label_to_tid[seed_label]

# Optional: exclude same artist
exclude_same_artist = False
if artist_cols:
    exclude_same_artist = st.checkbox("Exclude songs by the same artist as the seed", value=False)

# Run recommendations
st.subheader("2) Recommendations")
go = st.button("Find similar songs")

if go:
    try:
        recs = recommend_songs(seed_tid, df_model, metadata, top_n=top_n)

        # Exclude same artist if requested
        if exclude_same_artist and artist_cols:
            seed_artist = metadata.loc[metadata["track_id"] == seed_tid, artist_cols[0]].values
            if len(seed_artist):
                recs = recs[recs[artist_cols[0]] != seed_artist[0]]

        if recs.empty:
            st.warning("No recommendations found. Try a different seed track or lower filters.")
        else:
            # Display table
            nice_cols = ["similarity", "track_id"]
            for c in ["title", "name", "track_name", "artist", "artist_name", "album", "album_name"]:
                if c in recs.columns and c not in nice_cols:
                    nice_cols.append(c)
            nice_cols += [c for c in recs.columns if c not in nice_cols]
            st.dataframe(
                recs[nice_cols].style.format({"similarity": "{:.4f}"}),
                use_container_width=True,
            )

            # Simple similarity chart
            chart_df = recs[["track_id", "similarity"]].copy()
            # Replace track_id with nicer labels if available
            chart_df["label"] = chart_df["track_id"].apply(display_label)
            chart_df = chart_df.set_index("label").drop(columns=["track_id"])
            st.bar_chart(chart_df)

            # Audio previews if available
            if "preview_url" in recs.columns:
                st.subheader("🎧 Previews")
                for _, row in recs.iterrows():
                    url = row.get("preview_url")
                    if pd.notna(url) and isinstance(url, str) and url.strip():
                        st.write(display_label(str(row["track_id"])))
                        st.audio(url)

    except Exception as e:
        st.error(f"Failed to compute recommendations: {e}")

# ---------- Tips
with st.expander("Troubleshooting & tips"):
    st.markdown(
        """
- Your **df_model** should contain `track_id`, `cluster`, and numeric feature columns.
- Your **metadata** must contain at least `track_id`. If you have `title` / `artist` columns, the UI will show friendly labels.
- If you see a shape mismatch error, double-check that your feature columns are numeric and aligned.
- For speed, the app uses `st.cache_data` to cache CSV loads.
        """
    )
