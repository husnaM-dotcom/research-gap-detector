import streamlit as st
import plotly.express as px
from src.fetcher import fetch_papers
from src.embedder import cluster_papers
from src.extractor import extract_entities_and_limitations
from src.validator import build_gap_matrix, validate_gaps

st.set_page_config(page_title="AI Research Gap Detector & Validator", layout="wide")
st.title("AI Research Gap Detector & Validator")
st.caption("Semantic clustering, Method × Dataset gap discovery, and live arXiv novelty validation.")

with st.sidebar:
    st.header("Search Settings")
    topic = st.text_input("Research Topic", value="Federated Learning Healthcare")
    sample_size = st.slider("Papers to Analyze", min_value=30, max_value=150, value=60, step=10)
    run_btn = st.button("Detect & Validate Gaps", type="primary")


if run_btn and topic.strip():
    with st.spinner("1/4 Fetching papers from arXiv..."):
        df = fetch_papers(topic, max_results=sample_size)

    if df.empty:
        st.error("No papers found. Try a broader STEM or Computer Science topic.")
    else:
        with st.spinner("2/4 Generating embeddings & clustering sub-topics..."):
            df, sil_score = cluster_papers(df)

        with st.spinner("3/4 Extracting methods, datasets & limitations..."):
            df, lim_df = extract_entities_and_limitations(df)
            matrix = build_gap_matrix(df)

        with st.spinner("4/4 Validating candidate gaps via live arXiv cross-check..."):
            val_df = validate_gaps(matrix, topic)

        # Top 4 KPI Metric Cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Papers Analyzed", len(df))
        c2.metric("Sub-Topic Clusters", df["cluster"].nunique())
        c3.metric("Silhouette Score", sil_score if sil_score is not None else "N/A")
        c4.metric("Validated Gaps", len(val_df))

        # Three Interactive Tabs
        tab1, tab2, tab3 = st.tabs([
            "2D Research Landscape",
            "Gap Matrix & Validation",
            "Extracted Limitations",
        ])

        with tab1:
            fig = px.scatter(
                df,
                x="x",
                y="y",
                color="cluster",
                hover_data=["title", "year", "arxiv_id"],
                title="Semantic Map of Literature (UMAP + HDBSCAN)",
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            col_left, col_right = st.columns(2)
            with col_left:
                st.subheader("Method × Dataset Co-Occurrence")
                if not matrix.empty:
                    fig_heat = px.imshow(
                        matrix,
                        text_auto=True,
                        color_continuous_scale="Blues",
                    )
                    st.plotly_chart(fig_heat, use_container_width=True)
                else:
                    st.info("Not enough overlapping entities found—try increasing sample size.")

            with col_right:
                st.subheader("Live Novelty Validation Results")
                if not val_df.empty:
                    st.dataframe(val_df, use_container_width=True)
                else:
                    st.info("No zero-count cells found in the top matrix.")

        with tab3:
            st.subheader("Extracted Limitations & Open Challenges")
            if not lim_df.empty:
                st.dataframe(
                    lim_df[["year", "title", "sentence", "url"]],
                    column_config={"url": st.column_config.LinkColumn("arXiv Paper")},
                    use_container_width=True,
                )
            else:
                st.info("No limitation sentences matched in this sample.")

