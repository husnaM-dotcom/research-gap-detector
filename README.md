# AI Research Gap Detector & Validator

An interactive tool for exploring research gaps in STEM literature using arXiv papers.

## Overview

Finding a research direction can be challenging when relevant findings and limitations are spread across hundreds of papers. This tool brings that information together to help researchers understand existing work and identify areas worth investigating.

**Objectives:**
* Automatically organize large sets of research abstracts into clear sub-topics.
* Identify untested `Method × Dataset` combinations and verify their novelty against the live arXiv database.
* Extract direct, verifiable bottleneck and future-work statements with clickable source links.

**Intended Users:**
* **University Students:** Finding original ideas and literature citations for capstone projects, Master's theses, or research proposals.
* **Academic Researchers:** Surveying new domains quickly and avoiding duplicate experiments.

![2D Cluster Map](assets/cluster_map.jpeg)
![Gap Heatmap & Validation Results](assets/heatmap.jpeg)

## Features

* **Live arXiv Paper Retrieval:** Fetches up-to-date abstracts across STEM and quantitative fields with automatic duplicate removal and clean URL formatting.
* **2D Semantic Sub-Topic Mapping:** Groups similar papers into clusters and highlights emerging niche/outlier papers on an interactive scatter plot, complete with a Silhouette Score quality metric.
* **Method × Dataset Gap Heatmap:** Builds a co-occurrence grid to show which techniques have been tested on which datasets and spots zero-count intersections.
* **Live Novelty Validation:** Cross-checks zero-count intersections against the global arXiv corpus and assigns a `High`, `Medium`, or `Low` validity score to prevent false positives.
* **Extracted Limitations & Future Work:** Pulls bottleneck sentences from abstracts with publication years and one-click links to the original arXiv papers.
* **Interactive Dashboard:** provides a browser-based workspace for running topic searches and inspecting results.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Core application and pipeline development |
| Streamlit | Interactive web dashboard interface |
| Sentence-Transformers | Dense text embeddings and semantic deduplication |
| spaCy | Grammatical noun-chunk and sentence parsing |
| UMAP | Dimensionality reduction for 2D visualization |
| HDBSCAN | Unsupervised density-based sub-topic clustering |
| Scikit-Learn | Silhouette Score cluster quality evaluation |
| Plotly | Interactive scatter plots and co-occurrence heatmaps |
| Pandas | Tabular data manipulation and matrix construction |
| arXiv API | Live scientific paper retrieval and global validation |

### Architecture Flow

```text
                 User
                  |
                  v
         Streamlit Dashboard
              (app.py)
                  |
                  v
       arXiv Literature Fetcher
           (src/fetcher.py)
                  |
                  v
     Sentence-Transformer Embeddings
           (src/embedder.py)
                  |
          +-------+-------+
          |               |
          v               v
    UMAP Projection    HDBSCAN
          |               |
          +-------+-------+
                  |
                  v
      spaCy Entity & Limitation
              Extractor
          (src/extractor.py)
                  |
                  v
     Semantic Deduplication &
       Method x Dataset Grid
          (src/validator.py)
                  |
                  v
      Live Global arXiv Check
                  |
                  v
        Interactive Charts &
         Validation Tables
                  |
                  v
                 User
```

## Installation and Local Setup

### Prerequisites

* Python 3.9 or later.

### 1. Clone the Repository

```bash
git clone https://github.com/husnaM-dotcom/research-gap-detector.git
cd research-gap-detector
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 4. Start the Application

From the project root:

```bash
streamlit run app.py
```

The dashboard will open automatically at:

```text
http://localhost:8501
```

## Project Structure

```text
research-gap-detector/
├── app.py
├── assets
├── requirements.txt
├── README.md
└── src/
    ├── fetcher.py
    ├── embedder.py
    ├── extractor.py
    └── validator.py
```

## Future Improvements

* **Gap-to-Research-Question Generator:** Add an interactive action button next to any validated gap or limitation sentence that translates the bottleneck into 2–3 concrete thesis titles and step-by-step experimental blueprints.
* **Automatic Cluster Topic Labeling:** Use TF-IDF keyword extraction to automatically label each HDBSCAN cluster with descriptive sub-topic terms (e.g., `Cluster 0: Federated Learning, Privacy`) instead of numeric IDs.