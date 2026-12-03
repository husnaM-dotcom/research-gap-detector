import time
from collections import Counter
import arxiv
import pandas as pd
from sentence_transformers import SentenceTransformer, util

_dedup_model = SentenceTransformer("all-MiniLM-L6-v2")


def _merge_similar_terms(counts: Counter, threshold: float = 0.82) -> dict:
    """Automatically merges semantically near-duplicate phrases."""
    terms = [t for t, _ in counts.most_common(30)]
    if len(terms) <= 1:
        return {t: t for t in terms}

    embs = _dedup_model.encode(terms, convert_to_tensor=True)
    sim_matrix = util.cos_sim(embs, embs)
    mapping = {}

    for i, term in enumerate(terms):
        if term in mapping:
            continue
        mapping[term] = term
        for j in range(i + 1, len(terms)):
            if terms[j] not in mapping and float(sim_matrix[i][j]) >= threshold:
                mapping[terms[j]] = term
    return mapping


def build_gap_matrix(df: pd.DataFrame, top_k: int = 7) -> pd.DataFrame:
    """Builds a semantically deduplicated Method x Dataset co-occurrence matrix."""
    raw_m = Counter(m for sublist in df["methods"] for m in sublist)
    raw_d = Counter(d for sublist in df["datasets"] for d in sublist)

    m_map = _merge_similar_terms(raw_m)
    d_map = _merge_similar_terms(raw_d)

    clean_methods = [[m_map.get(m, m) for m in sub] for sub in df["methods"]]
    clean_datasets = [[d_map.get(d, d) for d in sub] for sub in df["datasets"]]

    m_counts = Counter(m for sub in clean_methods for m in sub)
    d_counts = Counter(d for sub in clean_datasets for d in sub)

    top_methods = [m for m, _ in m_counts.most_common(top_k)]
    top_datasets = [d for d, _ in d_counts.most_common(top_k)]

    matrix = pd.DataFrame(0, index=top_methods, columns=top_datasets)
    for m_list, d_list in zip(clean_methods, clean_datasets):
        for m in set(m_list):
            for d in set(d_list):
                if m in matrix.index and d in matrix.columns:
                    matrix.loc[m, d] += 1
    return matrix


def validate_gaps(matrix: pd.DataFrame, topic: str, max_checks: int = 5) -> pd.DataFrame:
    """Cross-checks empty matrix cells against arXiv globally to validate true novelty."""
    candidate_gaps = []
    for method in matrix.index:
        for dataset in matrix.columns:
            if matrix.loc[method, dataset] == 0:
                candidate_gaps.append((method, dataset))

    client = arxiv.Client(page_size=20, delay_seconds=1.0)
    validated = []

    for method, dataset in candidate_gaps[:max_checks]:
        check_query = f'all:"{method}" AND all:"{dataset}"'
        search = arxiv.Search(query=check_query, max_results=15)
        hits = list(client.results(search))
        global_count = len(hits)

        if global_count == 0:
            validity = "High (Novel Intersection)"
        elif global_count <= 3:
            validity = "Medium (Under-Explored)"
        else:
            validity = "Low (Exists Outside Sample)"

        validated.append({
            "Method": method,
            "Dataset / Domain": dataset,
            "Sample Count": 0,
            "Global arXiv Hits": global_count,
            "Gap Validity Score": validity,
        })
        time.sleep(0.5)

    return pd.DataFrame(validated)


if __name__ == "__main__":
    from fetcher import fetch_papers
    from extractor import extract_entities_and_limitations

    sample_df = fetch_papers("Federated Learning Healthcare", max_results=30)
    enriched_df, _ = extract_entities_and_limitations(sample_df)

    gap_matrix = build_gap_matrix(enriched_df)
    print("Deduplicated Method x Dataset Matrix:")
    print(gap_matrix)

    validated_df = validate_gaps(gap_matrix, "Federated Learning Healthcare", max_checks=5)
    print("\nValidated Research Gaps:")
    print(validated_df)
