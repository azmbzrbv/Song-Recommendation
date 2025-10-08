import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import create_engine, text, bindparam

def make_label(row):
    name  = (row["track_name"]  or "")[:40]
    artist= (row["artist_name"] or "")[:30]
    genre = (row["genre"]       or "")[:20]
    return f"{name} — {artist} · {genre}"


def recommend_songs(engine, track, top_n=10):
    """
    engine: SQLAlchemy engine
    track: dict-like with keys "id" (track_id string) and "cluster" (int)
    returns: DataFrame with columns ['track_id', 'similarity', ...metadata columns...]
    """
    track_id = track["id"]
    cluster = int(track["cluster"])

    with engine.begin() as conn:
        df_features = pd.read_sql(
            text("""
                SELECT * FROM df_model
                WHERE cluster = :cluster
            """),
            conn,
            params={"cluster": cluster},
        )

    if df_features.empty:
        return pd.DataFrame(columns=["track_id", "similarity"])

    
    if track_id not in df_features["track_id"].values:
        raise ValueError(f"Seed track_id {track_id} not found in df_model for cluster {cluster}.")


    
    non_feature_cols = [c for c in ["track_id", "cluster"] if c in df_features.columns]
    features_matrix = df_features.drop(columns=non_feature_cols).select_dtypes(include=[np.number]).copy()


    
    seed_mask = df_features["track_id"] == track_id
    x0 = features_matrix.loc[seed_mask].values.reshape(1, -1)


    
    if x0.shape[1] != features_matrix.shape[1]:
        raise ValueError("Feature dimensionality mismatch between target and candidates.")

    
    sims = cosine_similarity(x0, features_matrix).flatten()
    df_features = df_features.reset_index(drop=True).copy()
    df_features["similarity"] = sims


    recs = (
        df_features[df_features["track_id"] != track_id]
        .sort_values("similarity", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    if recs.empty:
        return recs[["track_id", "similarity"]]

   
    rec_ids = recs["track_id"].tolist()
    with engine.begin() as conn:
        qry = text("SELECT * FROM metadata WHERE track_id IN :ids").bindparams(bindparam("ids", expanding=True))
        metadata = pd.read_sql(qry, conn, params={"ids": rec_ids})

    
    out = recs.merge(metadata, on="track_id", how="left")
    cols = ["track_id", "similarity"] + [c for c in out.columns if c not in ("track_id", "similarity")]
    return out[['similarity', 'track_id', 'track_name', 'artist_name', 'genre', 'year']]
    

st.set_page_config(page_title="Song Recommender", layout="wide")
st.title("🔎 Song Recommender")

@st.cache_resource
def get_engine():
    return create_engine(st.secrets["postgres_url"], future=True)

engine = get_engine()
selected_track_id = None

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
        
        option_ids = results["track_id"].tolist()

        
        label_map = {
            r["track_id"]: make_label(r)
            for _, r in results.iterrows()
        }

        
        prev_id = st.session_state.get("track_choice_id")
        if prev_id in option_ids:
            default_index = option_ids.index(prev_id)
        else:
            default_index = None  

        selected_track_id = st.selectbox(
            "Choose a track",
            option_ids,
            index=default_index,
            key="track_choice_id",  
            format_func=lambda tid: label_map.get(tid, tid),
            placeholder="Type to search songs…",
            help="Start typing to filter by title/artist/genre",
        )

        if selected_track_id:
            st.success(f"✅ Selected track: {selected_track_id}")




def get_track_info(engine, track_id):
    """Return a dict with 'id' and 'cluster' (and optionally metadata)."""
    with engine.begin() as conn:
        df = pd.read_sql(
            text("SELECT track_id, cluster FROM df_model WHERE track_id = :tid"),
            conn,
            params={"tid": track_id},
        )
    if df.empty:
        return None
    row = df.iloc[0]
    return {"id": row["track_id"], "cluster": int(row["cluster"])}


if selected_track_id and st.button("Recommend"):
    st.session_state["last_selected"] = selected_track_id

    seed = get_track_info(engine, selected_track_id)
    if seed is None:
        st.error("Seed track not found in df_model.")
    else:
        with st.spinner("Computing recommendations..."):
            try:
                recs = recommend_songs(engine, seed)
            except Exception as e:
                st.error(f"Recommendation error: {e}")
                recs = None

        if recs is None or recs.empty:
            st.warning("No recommendations found.")
        else:
            st.session_state["last_recs"] = recs
            display_cols = ["similarity", "track_id"]
            for c in ["track_name", "artist_name", "album", "genre", "year"]:
                if c in recs.columns and c not in display_cols:
                    display_cols.append(c)
            display_cols += [c for c in recs.columns if c not in display_cols]

            st.subheader("Recommended songs")
            st.dataframe(recs[display_cols].style.format({"similarity": "{:.4f}"}), use_container_width=True)

            media_cols = []
            if "preview_url" in recs.columns:
                media_cols.append("preview_url")
            if "image_url" in recs.columns:
                media_cols.append("image_url")

            if media_cols:
                st.subheader("Previews")
                for _, row in recs.iterrows():
                    title = row.get("track_name") or row["track_id"]
                    artist = row.get("artist_name") or ""
                    st.markdown(f"**{title}** — {artist}")

                    if "image_url" in recs.columns and pd.notna(row.get("image_url")):
                        st.image(row["image_url"], width=96)

                    if "preview_url" in recs.columns and pd.notna(row.get("preview_url")):
                        st.audio(row["preview_url"])

        
            csv = recs.to_csv(index=False)
            st.download_button("Download recommendations (CSV)", csv, file_name="recommendations.csv", mime="text/csv")
