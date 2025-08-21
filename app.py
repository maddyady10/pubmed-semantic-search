import streamlit as st
from typing import List, Dict, Tuple
import pandas as pd
import io

from query_processing import expand_query
from pubmed_client import search_pmids, fetch_pubmed_details
from embeddings import get_embedding_model, encode_texts
from vector_store import VectorIndex


st.set_page_config(page_title="PubMed Semantic Search", layout="wide")


@st.cache_resource(show_spinner=False)
def cached_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    return get_embedding_model(model_name)


@st.cache_data(show_spinner=False)
def cached_expand_query(query: str, email: str):
    return expand_query(query, email=email)


@st.cache_data(show_spinner=False)
def cached_search_pmids(query: str, retmax: int, email: str):
    return search_pmids(query, retmax=retmax, email=email)


@st.cache_data(show_spinner=False)
def cached_fetch_details(pmids: List[str], email: str):
    return fetch_pubmed_details(pmids, email=email)


def convert_results_to_csv(results: List[Dict]) -> str:
    """Convert results to CSV format for download"""
    data = []
    for r in results:
        conf_pct = round(max(0.0, min(1.0, r["score"])) * 100, 1)
        data.append({
            "Rank": r["rank"],
            "Title": r.get("title", ""),
            "Authors": ", ".join(r.get("authors", [])),
            "Journal": r.get("journal", ""),
            "Year": r.get("year", ""),
            "Confidence": f"{conf_pct}%",
            "PMID": r.get("pmid", ""),
            "DOI": r.get("doi", ""),
            "URL": r.get("url", ""),
            "Abstract": r.get("abstract", "")
        })
    
    df = pd.DataFrame(data)
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue()


def render_sidebar() -> Tuple[str, int, int, str]:
    st.sidebar.header("Settings")
    email = st.sidebar.text_input("NCBI Email", value="221501072@rajalakshmi.edu.in")
    retmax = st.sidebar.slider("Articles to fetch from PubMed", 50, 1000, 200, step=50)
    top_n = st.sidebar.slider("Top N results to display", 5, 100, 20, step=5)
    
    st.sidebar.header("Embedding Model")
    from embeddings import AVAILABLE_MODELS
    
    # Create model selection dropdown
    model_options = list(AVAILABLE_MODELS.keys())
    selected_model = st.sidebar.selectbox(
        "Choose Embedding Model",
        model_options,
        index=0,
        format_func=lambda x: f"{x} - {AVAILABLE_MODELS[x]['description']}"
    )
    
    # Show model info
    model_info = AVAILABLE_MODELS[selected_model]
    st.sidebar.info(f"**Model Type:** {model_info['type'].replace('_', ' ').title()}")
    
    # Download section
    st.sidebar.header("Download Results")
    if 'results' in st.session_state and st.session_state.results:
        csv_data = convert_results_to_csv(st.session_state.results)
        st.sidebar.download_button(
            label="Download Results as CSV",
            data=csv_data,
            file_name=f"pubmed_results_{st.session_state.get('query', 'search')}.csv",
            mime="text/csv"
        )
    
    return email, retmax, top_n, selected_model


def main():
    st.title("PubMed Semantic Search")
    st.caption("Semantic retrieval over PubMed using query expansion, embeddings, and FAISS")

    email, retmax, top_n, model_name = render_sidebar()

    query = st.text_input("Enter your query", value="heart attack air pollution")
    go = st.button("Search", type="primary")

    if go and query.strip():
        # Store query in session state
        st.session_state.query = query
        
        with st.spinner("Expanding query (stopwords, MeSH synonyms, boolean structuring)..."):
            expanded_query, synonyms_map, tokens = cached_expand_query(query, email=email)

        st.write("Expanded Boolean Query:")
        st.code(expanded_query, language="text")

        with st.spinner("Searching PubMed (PMIDs)..."):
            pmids = cached_search_pmids(expanded_query, retmax=retmax, email=email)
            st.write(f"Found {len(pmids)} PMIDs from PubMed")

        if not pmids:
            st.warning("No results from PubMed. Try adjusting the query or settings.")
            return

        with st.spinner("Fetching article details (titles, abstracts, metadata)..."):
            articles = cached_fetch_details(pmids, email=email)

        if not articles:
            st.warning("No article details fetched. Please retry.")
            return

        texts = [f"{a.get('title','')}\n\n{a.get('abstract','')}".strip() for a in articles]
        model = cached_model(model_name)

        with st.spinner("Embedding and indexing articles..."):
            doc_vectors = encode_texts(texts, model)
            index = VectorIndex.build(doc_vectors)

        with st.spinner("Embedding query and retrieving top matches..."):
            query_vectors = encode_texts([query], model)
            query_vector = query_vectors[0]  # Get the first (and only) query vector
            
            scores, indices = index.search(query_vector, top_k=min(top_n, len(articles)))

        results = []
        for rank, (score, idx) in enumerate(zip(scores, indices), start=1):
            art = articles[idx]
            results.append({
                "rank": rank,
                "score": float(score),
                "pmid": art.get("pmid"),
                "title": art.get("title"),
                "authors": art.get("authors", []),
                "journal": art.get("journal"),
                "year": art.get("year"),
                "doi": art.get("doi"),
                "url": art.get("url"),
                "abstract": art.get("abstract"),
            })

        # Store results in session state
        st.session_state.results = results

    # Display results if available in session state
    if 'results' in st.session_state and st.session_state.results:
        results = st.session_state.results
        
        st.subheader("Results")
        
        # Sort controls
        sort_options = ["Relevance (Default)", "Confidence (High to Low)", "Confidence (Low to High)", 
                       "Year (Newest First)", "Year (Oldest First)", "Title A-Z", "Title Z-A"]
        sort_by = st.selectbox("Sort Results by", sort_options)
        
        # Apply sorting
        sorted_results = results.copy()
        
        try:
            if sort_by == "Relevance (Default)":
                # Keep original order
                pass
            elif sort_by == "Confidence (High to Low)":
                sorted_results.sort(key=lambda x: float(x["score"]), reverse=True)
            elif sort_by == "Confidence (Low to High)":
                sorted_results.sort(key=lambda x: float(x["score"]))
            elif sort_by == "Year (Newest First)":
                sorted_results.sort(key=lambda x: int(x.get("year", 0)), reverse=True)
            elif sort_by == "Year (Oldest First)":
                sorted_results.sort(key=lambda x: int(x.get("year", 9999)))
            elif sort_by == "Title A-Z":
                sorted_results.sort(key=lambda x: str(x.get("title", "")).lower())
            elif sort_by == "Title Z-A":
                sorted_results.sort(key=lambda x: str(x.get("title", "")).lower(), reverse=True)
            
        except Exception as e:
            st.error(f"Sorting error: {str(e)}")
            # If sorting fails, keep original order
            sorted_results = results.copy()
        
        # Display sorted results
        for i, r in enumerate(sorted_results):
            conf_pct = round(max(0.0, min(1.0, r["score"])) * 100, 1)
            
            # Create a beautiful card-like container
            with st.container():
                # Title with rank and confidence badge
                col1, col2 = st.columns([0.9, 0.1])
                with col1:
                    st.markdown(f"### {r['rank']}. {r['title']}")
                with col2:
                    # Confidence badge with color coding
                    if conf_pct >= 80:
                        badge_color = "🟢"
                        badge_bg = "#d4edda"
                        badge_text = "#155724"
                    elif conf_pct >= 60:
                        badge_color = "🟡"
                        badge_bg = "#fff3cd"
                        badge_text = "#856404"
                    elif conf_pct >= 40:
                        badge_color = "🟠"
                        badge_bg = "#f8d7da"
                        badge_text = "#721c24"
                    else:
                        badge_color = "🔴"
                        badge_bg = "#f8d7da"
                        badge_text = "#721c24"
                    
                    st.markdown(f"""
                    <div style='
                        text-align: center; 
                        padding: 8px 12px; 
                        background-color: {badge_bg}; 
                        color: {badge_text};
                        border-radius: 15px; 
                        border: 1px solid {badge_text};
                        font-weight: bold;
                        font-size: 14px;
                        display: inline-block;
                        min-width: 80px;
                    '>
                        {badge_color} {conf_pct}%
                    </div>
                    """, unsafe_allow_html=True)
                
                # Metadata in organized columns
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if r.get("year"):
                        st.markdown(f"**📅 Year:** {r['year']}")
                    if r.get("journal"):
                        st.markdown(f"**📚 Journal:** {r['journal']}")
                
                with col2:
                    if r.get("authors"):
                        authors_text = ", ".join(r["authors"][:3])  # Show first 3 authors
                        if len(r["authors"]) > 3:
                            authors_text += f" et al. ({len(r['authors'])} total)"
                        st.markdown(f"**👥 Authors:** {authors_text}")
                
                with col3:
                    if r.get("pmid"):
                        st.markdown(f"**🔗 PMID:** [{r['pmid']}]({r['url']})")
                    if r.get("doi"):
                        st.markdown(f"**📄 DOI:** {r['doi']}")
                
                # Abstract in expandable section with better formatting
                with st.expander("📖 **Read Abstract**", expanded=False):
                    abstract_text = r.get("abstract", "No abstract available.")
                    if abstract_text != "No abstract available.":
                        # Use Streamlit's native styling for better theme compatibility
                        st.markdown("**Abstract:**")
                        st.markdown(abstract_text)
                    else:
                        st.info("Abstract not available for this article.")
                
                # Quick action buttons
                col1, col2, col3 = st.columns(3)
                with col1:
                    if r.get("url"):
                        st.markdown(f"[🔍 View on PubMed]({r['url']})")
                with col2:
                    if r.get("doi"):
                        st.markdown(f"[📄 View DOI](https://doi.org/{r['doi']})")
                with col3:
                    st.markdown(f"**Rank:** #{r['rank']} | **Score:** {conf_pct}%")
                
                # Separator between articles
                st.markdown("---")


if __name__ == "__main__":
    main()
