import time
import arxiv
import pandas as pd
from collections import Counter

def build_gap_matrix(df: pd.DataFrame, top_k: int = 7) -> pd.DataFrame:
    """Builds a Method x Dataset co-occurrence matrix to spot zero-count gaps."""
    m_counts = Counter(m for sublist in df["methods"] for m in sublist)
    d_counts = Counter(d for sublist in df["datasets"] for d in sublist)
    
    top_methods = [m for m, _ in m_counts.most_common(top_k)]
    top_datasets = [d for d, _ in d_counts.most_common(top_k)]
    
    matrix = pd.DataFrame(0, index=top_methods, columns=top_datasets)
    for _, row in df.iterrows():
        for m in row["methods"]:
            for d in row["datasets"]:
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
        check_query = f'all:"{method}" AND all:"{dataset}" AND all:"{topic}"'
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
            "Gap Validity Score": validity
        })
        time.sleep(0.5)
        
    return pd.DataFrame(validated)


if __name__ == "__main__":
    from fetcher import fetch_papers
    from extractor import extract_entities_and_limitations

    sample_df = fetch_papers("Federated Learning Healthcare", max_results=25)
    enriched_df, _ = extract_entities_and_limitations(sample_df)

    gap_matrix = build_gap_matrix(enriched_df)
    print("Method x Dataset Matrix:")
    print(gap_matrix)

    validated_df = validate_gaps(gap_matrix, "Federated Learning Healthcare", max_checks=5)
    print("\nValidated Research Gaps:")
    print(validated_df)