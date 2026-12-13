"""
ui/app.py
---------
Streamlit dashboard for the Custom Vector Search Engine & Benchmarking Platform.

Run locally::

    streamlit run ui/app.py
"""

import json
from pathlib import Path
import sys

# Ensure project root is on sys.path when launched via `streamlit run ui/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from api.main import IngestRequest, SearchRequest, SearchService

st.set_page_config(
    page_title="Custom Vector Search Engine",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def get_service() -> SearchService:
    return SearchService(storage_dir="results/store", results_dir="results")


def main() -> None:
    service = get_service()

    st.title("Custom Vector Search Engine & Benchmarking Platform")
    st.caption(
        f"Indexed chunks: {len(service.store)} | "
        f"Embedding backend: {service.embedder.active_backend} ({service.embedder.dimension}D)"
    )

    tab_search, tab_ingest, tab_bench = st.tabs(
        ["Search", "Ingest Documents", "Benchmarks"]
    )

    with tab_ingest:
        st.subheader("Add Documents")
        uploaded = st.file_uploader(
            "Upload .txt or .md files",
            type=["txt", "md"],
            accept_multiple_files=True,
        )
        raw_text = st.text_area(
            "Or paste document text (separate multiple documents with ---)",
            height=160,
        )
        col1, col2 = st.columns(2)
        chunk_size = col1.number_input("Chunk size (words)", min_value=10, value=120)
        overlap = col2.number_input("Overlap (words)", min_value=0, value=20)

        if st.button("Ingest & Index", type="primary"):
            docs: list[str] = []
            if uploaded:
                for f in uploaded:
                    docs.append(f.read().decode("utf-8", errors="ignore"))
            if raw_text.strip():
                docs.extend(
                    part.strip() for part in raw_text.split("---") if part.strip()
                )

            if not docs:
                st.warning("Provide at least one file or text snippet.")
            else:
                resp = service.ingest(
                    IngestRequest(
                        documents=docs,
                        chunk_size=int(chunk_size),
                        overlap=int(overlap),
                    )
                )
                st.success(
                    f"Indexed {resp.chunks_added} chunks "
                    f"(total: {resp.total_indexed}, backend: {resp.embedding_backend})."
                )

    with tab_search:
        st.subheader("Semantic, Keyword & Hybrid Search")
        query = st.text_input("Query", placeholder="e.g., approximate nearest neighbor hnsw")
        col1, col2, col3 = st.columns(3)
        mode = col1.selectbox(
            "Engine Mode",
            options=["hybrid", "hnsw", "brute_force", "bm25"],
            index=0,
        )
        top_k = col2.slider("Top-K", min_value=1, max_value=25, value=5)
        ef_search = col3.slider("HNSW ef_search", min_value=10, max_value=200, value=50)

        if st.button("Search", type="primary"):
            if len(service.store) == 0:
                st.warning("No documents indexed yet. Use the 'Ingest Documents' tab first.")
            elif not query.strip():
                st.warning("Enter a search query.")
            else:
                res = service.search(
                    SearchRequest(
                        query=query,
                        mode=mode,  # type: ignore[arg-type]
                        top_k=int(top_k),
                        ef_search=int(ef_search),
                    )
                )
                st.info(f"Mode: `{res.mode}` | Latency: `{res.latency_ms:.3f} ms` | Hits: {len(res.results)}")
                for rank, hit in enumerate(res.results, start=1):
                    with st.container(border=True):
                        st.markdown(f"**#{rank} `{hit.id}`** — Score: `{hit.score:.4f}`")
                        st.write(hit.text)

    with tab_bench:
        st.subheader("Benchmark Reports & Trade-off Charts")
        report_path = Path("results/benchmark_results.json")
        if not report_path.exists():
            st.info(
                "No benchmark results found yet. Run `python -m benchmark.runner` "
                "and `python -c \"from benchmark.plots import generate_benchmark_plots; generate_benchmark_plots()\"`."
            )
        else:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            st.json(report.get("metadata", {}), expanded=False)
            st.dataframe(report.get("results", []), use_container_width=True)

            for chart_name in ("recall_vs_qps.png", "latency_comparison.png"):
                chart_path = Path("results") / chart_name
                if chart_path.exists():
                    st.image(str(chart_path), caption=chart_name)


if __name__ == "__main__":
    main()
