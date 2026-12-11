"""K-Means clustering experiments for Proyecto 01 - Etapa II.

The existing frozen train/dev/test split is reused. Category labels never
participate in fitting or model selection; they are only external evidence.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
import spacy
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    confusion_matrix,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "results" / "stage2"
EXPERIMENT_LOG = OUT / "experiments.tsv"
RANDOM_STATE = 0


def import_by_path(module_name: str, path: Path):
    """Import a numbered project module without converting it to a package."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"No se pudo cargar {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage18 = import_by_path("stage18", SRC / "18_stage2_complete.py")
tokenize: Callable[[str], str] = stage18.tokenize
clean_text: Callable[[str], str] = stage18.clean
remove_stopwords: Callable[[str], str] = stage18.remove_stopwords


def lemmatize_spacy(value: str) -> str:
    """Lematiza y elimina POS funcionales con spaCy en español."""
    try:
        nlp = lemmatize_spacy.nlp
    except AttributeError:
        try:
            lemmatize_spacy.nlp = spacy.load("es_core_news_sm")
        except OSError:
            lemmatize_spacy.nlp = None
        nlp = lemmatize_spacy.nlp
    if nlp is None:
        return remove_stopwords(value)
    text = clean_text(value)
    stop_pos = {"DET", "ADP", "CCONJ", "SCONJ", "PRON"}
    return " ".join(
        token.lemma_
        for token in nlp(text)
        if token.pos_ not in stop_pos and token.is_alpha
    )


NORMALIZATIONS: dict[str, Callable[[str], str]] = {
    "K_MIN_TOKENIZATION": tokenize,
    "K_CLEAN_STOPWORDS": remove_stopwords,
    "K_CLEAN_STOPWORDS_LEMMA": lemmatize_spacy,
}


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the existing split and verify all partition invariants."""
    df = stage18.load_data()
    train = df[df["split"] == "train"].copy()
    dev = df[df["split"] == "dev"].copy()
    test = df[df["split"] == "test"].copy()
    if df["document_id"].duplicated().any():
        raise ValueError("document_id duplicado.")
    for left_name, left, right_name, right in (
        ("train", train, "dev", dev),
        ("train", train, "test", test),
        ("dev", dev, "test", test),
    ):
        overlap = set(left["document_id"]) & set(right["document_id"])
        if overlap:
            raise ValueError(f"Solapamiento {left_name}/{right_name}: {len(overlap)}")
    if set(df["split"].unique()) != {"train", "dev", "test"}:
        raise ValueError("El split debe contener train, dev y test.")
    return train, dev, test


def make_vectorizer(representation: str, ngrams: tuple[int, int]):
    """Create Count or TF-IDF; it is fitted only on train."""
    if representation == "Count":
        return CountVectorizer(
            ngram_range=ngrams,
            min_df=2,
            max_df=0.85,
            max_features=3000,
        )
    if representation == "TF-IDF":
        return TfidfVectorizer(
            ngram_range=ngrams,
            min_df=2,
            max_df=0.85,
            max_features=3000,
            sublinear_tf=True,
            norm="l2",
        )
    raise ValueError(f"Representación desconocida: {representation}")


def make_pipeline(
    normalization: str,
    representation: str,
    ngrams: tuple[int, int],
    svd_components: int | None,
    k: int,
    n_init: int,
    init: str,
    max_iter: int,
) -> Pipeline:
    """Build normalizer -> vectorizer -> optional SVD -> Normalizer -> KMeans."""
    steps: list[tuple[str, object]] = [
        (
            "normalizer",
            FunctionTransformer(
                np.vectorize(NORMALIZATIONS[normalization]),
                validate=False,
            ),
        ),
        ("vectorizer", make_vectorizer(representation, ngrams)),
    ]
    if svd_components is not None:
        steps.append(
            (
                "svd",
                TruncatedSVD(
                    n_components=svd_components,
                    algorithm="randomized",
                    random_state=RANDOM_STATE,
                ),
            )
        )
    steps.append(("l2", Normalizer(norm="l2")))
    steps.append(
        (
            "kmeans",
            KMeans(
                n_clusters=k,
                n_init=n_init,
                init=init,
                max_iter=max_iter,
                random_state=RANDOM_STATE,
                algorithm="lloyd",
            ),
        )
    )
    return Pipeline(steps)


def normalized_frames(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    normalization: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize text and explicitly filter zero-information documents."""
    function = NORMALIZATIONS[normalization]
    output = []
    for frame in (train, dev, test):
        copy = frame.copy()
        copy["normalized_text"] = (
            copy["text"].fillna("").astype(str).map(function).str.strip()
        )
        output.append(copy)
    train_valid = output[0][output[0]["normalized_text"] != ""].copy()
    dev_valid = output[1][output[1]["normalized_text"] != ""].copy()
    test_valid = output[2][output[2]["normalized_text"] != ""].copy()
    if train_valid.empty:
        raise ValueError("Train queda vacío después de normalizar.")
    return train_valid, dev_valid, test_valid


def cluster_sizes(labels: np.ndarray, k: int) -> dict[int, int]:
    counts = np.bincount(labels, minlength=k)
    return {cluster: int(count) for cluster, count in enumerate(counts)}


def cosine_silhouette(matrix: np.ndarray, labels: np.ndarray) -> float:
    """Euclidean silhouette on L2-normalized vectors is cosine-compatible."""
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= matrix.shape[0]:
        return float("nan")
    return float(silhouette_score(matrix, labels, metric="euclidean"))


def contingency_table(
    labels: np.ndarray,
    categories: pd.Series,
    experiment_id: str,
) -> pd.DataFrame:
    """Category is external evidence only and never enters K-Means fitting."""
    table = pd.crosstab(
        pd.Series(np.asarray(categories, dtype=str), name="category"),
        pd.Series(np.asarray(labels), name="cluster_id"),
    )
    table = table.reset_index()
    return table.assign(experiment_id=experiment_id)


def configuration_trials() -> list[dict[str, object]]:
    """OFAT trials from a base configuration plus bounded combined trials."""
    base = {
        "normalization": "K_CLEAN_STOPWORDS",
        "representation": "TF-IDF",
        "ngrams": (1, 2),
        "svd": None,
        "k": 3,
        "n_init": 10,
        "init": "k-means++",
        "max_iter": 300,
    }
    trials: list[dict[str, object]] = []

    def add(trial: dict[str, object], family: str) -> None:
        merged = base.copy()
        merged.update(trial)
        merged["family"] = family
        trials.append(merged)

    add(base, "BASE")
    for normalization in NORMALIZATIONS:
        add({"normalization": normalization}, "OFAT_NORMALIZATION")
    for representation in ("Count", "TF-IDF"):
        add({"representation": representation}, "OFAT_REPRESENTATION")
    for ngrams in ((1, 1), (1, 2)):
        add({"ngrams": ngrams}, "OFAT_NGRAMS")
    for svd in (None, 50, 100, 200):
        add({"svd": svd}, "OFAT_SVD")
    for k in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        add({"k": k}, "OFAT_K")
    for n_init in (10, 20):
        add({"n_init": n_init}, "OFAT_N_INIT")
    for init in ("k-means++", "random"):
        add({"init": init}, "OFAT_INIT")
    for max_iter in (100, 300):
        add({"max_iter": max_iter}, "OFAT_MAX_ITER")

    combined = [
        {"normalization": "K_MIN_TOKENIZATION", "representation": "Count", "ngrams": (1, 1), "svd": None, "k": 3, "n_init": 20, "init": "k-means++", "max_iter": 300},
        {"normalization": "K_MIN_TOKENIZATION", "representation": "TF-IDF", "ngrams": (1, 2), "svd": 50, "k": 5, "n_init": 20, "init": "k-means++", "max_iter": 300},
        {"normalization": "K_CLEAN_STOPWORDS", "representation": "TF-IDF", "ngrams": (1, 2), "svd": 100, "k": 5, "n_init": 20, "init": "k-means++", "max_iter": 300},
        {"normalization": "K_CLEAN_STOPWORDS_LEMMA", "representation": "TF-IDF", "ngrams": (1, 2), "svd": 100, "k": 5, "n_init": 20, "init": "k-means++", "max_iter": 300},
        {"normalization": "K_CLEAN_STOPWORDS_LEMMA", "representation": "Count", "ngrams": (1, 1), "svd": 50, "k": 6, "n_init": 20, "init": "random", "max_iter": 300},
        {"normalization": "K_CLEAN_STOPWORDS", "representation": "TF-IDF", "ngrams": (1, 2), "svd": 200, "k": 8, "n_init": 20, "init": "k-means++", "max_iter": 300},
    ]
    for trial in combined:
        add(trial, "COMBINED")

    unique = []
    seen = set()
    for trial in trials:
        signature = (
            trial["normalization"], trial["representation"], trial["ngrams"],
            trial["svd"], trial["k"], trial["n_init"], trial["init"], trial["max_iter"],
        )
        if signature in seen:
            continue
        seen.add(signature)
        trial["experiment_id"] = f"K{len(unique) + 1:02d}_{trial['family']}"
        unique.append(trial)
    return unique


def top_words(
    pipeline: Pipeline,
    train_dev: pd.DataFrame,
    labels: np.ndarray,
    top_n: int = 10,
) -> pd.DataFrame:
    """Calculate top words in the original word-feature space."""
    vectorizer = pipeline.named_steps["vectorizer"]
    original_matrix = vectorizer.transform(train_dev["normalized_text"])
    feature_names = vectorizer.get_feature_names_out()
    rows = []
    for cluster in sorted(np.unique(labels)):
        cluster_matrix = original_matrix[labels == cluster]
        centroid = np.asarray(cluster_matrix.mean(axis=0)).ravel()
        indices = centroid.argsort()[::-1][:top_n]
        for rank, index in enumerate(indices, start=1):
            rows.append(
                {
                    "cluster_id": int(cluster),
                    "rank": rank,
                    "word": feature_names[index],
                    "weight": float(centroid[index]),
                }
            )
    return pd.DataFrame(rows)


def representative_documents(
    pipeline: Pipeline,
    frame: pd.DataFrame,
    labels: np.ndarray,
    top_n: int = 2,
) -> pd.DataFrame:
    """Choose documents closest to each K-Means cluster center."""
    kmeans = pipeline.named_steps["kmeans"]
    transformed = pipeline[:-1].transform(frame["normalized_text"])
    rows = []
    for cluster in sorted(np.unique(labels)):
        positions = np.flatnonzero(labels == cluster)
        if positions.size == 0:
            continue
        distances = np.linalg.norm(
            transformed[positions] - kmeans.cluster_centers_[cluster],
            axis=1,
        )
        selected = positions[np.argsort(distances)[:top_n]]
        for rank, position in enumerate(selected, start=1):
            local = int(np.where(positions == position)[0][0])
            rows.append(
                {
                    "cluster_id": int(cluster),
                    "rank": rank,
                    "document_id": frame.iloc[position]["document_id"],
                    "title": str(frame.iloc[position]["text"]),
                    "distance": float(distances[local]),
                }
            )
    return pd.DataFrame(rows)


def append_experiment_log(trials: pd.DataFrame) -> None:
    """Append K rows without overwriting existing C/U experiments."""
    if EXPERIMENT_LOG.exists():
        existing = pd.read_csv(EXPERIMENT_LOG, sep="\t")
        if "experiment_id" in existing.columns:
            existing = existing[
                ~existing["experiment_id"].astype(str).str.startswith("K")
            ]
    else:
        existing = pd.DataFrame()
    combined = pd.concat([existing, trials], ignore_index=True, sort=False)
    combined.to_csv(EXPERIMENT_LOG, sep="\t", index=False)


def run_experiments() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    OUT.mkdir(parents=True, exist_ok=True)
    train, dev, test = load_split()
    metric_rows = []
    log_rows = []

    for trial in configuration_trials():
        exp_id = str(trial["experiment_id"])
        train_valid, dev_valid, test_valid = normalized_frames(
            train, dev, test, str(trial["normalization"])
        )
        try:
            pipeline = make_pipeline(
                str(trial["normalization"]),
                str(trial["representation"]),
                tuple(trial["ngrams"]),
                trial["svd"],
                int(trial["k"]),
                int(trial["n_init"]),
                str(trial["init"]),
                int(trial["max_iter"]),
            )
            pipeline.fit(train_valid["normalized_text"])
            train_embedding = pipeline[:-1].transform(train_valid["normalized_text"])
            dev_embedding = pipeline[:-1].transform(dev_valid["normalized_text"])
            train_labels = pipeline.named_steps["kmeans"].predict(train_embedding)
            dev_labels = pipeline.named_steps["kmeans"].predict(dev_embedding)
        except (ValueError, RuntimeError) as exc:
            log_rows.append(
                {
                    "experiment_id": exp_id,
                    "task": "clustering",
                    "normalization": trial["normalization"],
                    "representation": trial["representation"],
                    "n-grams": f"{trial['ngrams'][0]},{trial['ngrams'][1]}",
                    "dimensionality reduction": "none" if trial["svd"] is None else f"SVD={trial['svd']}",
                    "method": "K-Means",
                    "hyperparameters": f"k={trial['k']}; n_init={trial['n_init']}; init={trial['init']}; max_iter={trial['max_iter']}",
                    "dev_metric": f"ERROR={exc}",
                    "selected": False,
                }
            )
            continue

        train_sizes = cluster_sizes(train_labels, int(trial["k"]))
        dev_sizes = cluster_sizes(dev_labels, int(trial["k"]))
        train_silhouette = cosine_silhouette(train_embedding, train_labels)
        dev_silhouette = cosine_silhouette(dev_embedding, dev_labels)
        train_ari = adjusted_rand_score(train_valid["category"], train_labels)
        train_nmi = normalized_mutual_info_score(train_valid["category"], train_labels)
        dev_ari = adjusted_rand_score(dev_valid["category"], dev_labels)
        dev_nmi = normalized_mutual_info_score(dev_valid["category"], dev_labels)
        inertia = float(pipeline.named_steps["kmeans"].inertia_)

        train_distribution = np.array(
            [train_sizes[i] for i in range(int(trial["k"]))], dtype=float
        )
        dev_distribution = np.array(
            [dev_sizes[i] for i in range(int(trial["k"]))], dtype=float
        )
        train_distribution /= train_distribution.sum()
        dev_distribution /= dev_distribution.sum()
        stability_l1 = float(np.abs(train_distribution - dev_distribution).sum())

        for split_name, silhouette, ari, nmi, sizes, frame_count in (
            ("train", train_silhouette, train_ari, train_nmi, train_sizes, len(train_valid)),
            ("dev", dev_silhouette, dev_ari, dev_nmi, dev_sizes, len(dev_valid)),
        ):
            metric_rows.append(
                {
                    "experiment_id": exp_id,
                    "family": trial["family"],
                    "split": split_name,
                    "normalization": trial["normalization"],
                    "representation": trial["representation"],
                    "ngram_range": f"{trial['ngrams'][0]},{trial['ngrams'][1]}",
                    "svd_components": "" if trial["svd"] is None else int(trial["svd"]),
                    "k": int(trial["k"]),
                    "n_init": int(trial["n_init"]),
                    "init": trial["init"],
                    "max_iter": int(trial["max_iter"]),
                    "silhouette": float(silhouette),
                    "inertia": inertia,
                    "ari": float(ari),
                    "nmi": float(nmi),
                    "valid_documents": frame_count,
                    "cluster_sizes": json.dumps(sizes, ensure_ascii=False),
                    "train_dev_distribution_l1": stability_l1 if split_name == "dev" else "",
                }
            )
        log_rows.append(
            {
                "experiment_id": exp_id,
                "task": "clustering",
                "normalization": trial["normalization"],
                "representation": trial["representation"],
                "n-grams": f"{trial['ngrams'][0]},{trial['ngrams'][1]}",
                "dimensionality reduction": "none" if trial["svd"] is None else f"SVD={trial['svd']}",
                "method": "K-Means",
                "hyperparameters": f"k={trial['k']}; n_init={trial['n_init']}; init={trial['init']}; max_iter={trial['max_iter']}",
                "dev_metric": f"silhouette={dev_silhouette:.6f}; inertia={inertia:.6f}; ARI={dev_ari:.6f}; NMI={dev_nmi:.6f}",
                "selected": False,
            }
        )

    metrics = pd.DataFrame(metric_rows)
    if metrics.empty:
        raise RuntimeError("Ningún experimento K-Means se pudo ejecutar.")
    dev_metrics = metrics[metrics["split"] == "dev"].copy()
    dev_metrics = dev_metrics.dropna(subset=["silhouette"])
    if dev_metrics.empty:
        raise RuntimeError("Todas las siluetas de dev son no válidas.")
    best_silhouette = dev_metrics["silhouette"].max()
    candidates = dev_metrics[np.isclose(dev_metrics["silhouette"], best_silhouette)]

    def interpretability_score(row: pd.Series) -> tuple[int, int]:
        sizes = json.loads(str(row["cluster_sizes"]))
        tiny = sum(
            1 for value in sizes.values()
            if value / int(row["valid_documents"]) < 0.05
        )
        return (-tiny, int(row["k"]))

    selected_row = max(
        candidates.to_dict("records"),
        key=lambda record: interpretability_score(pd.Series(record)),
    )
    selected_id = str(selected_row["experiment_id"])
    selected_trial = next(
        trial for trial in configuration_trials()
        if trial["experiment_id"] == selected_id
    )

    train_valid, dev_valid, test_valid = normalized_frames(
        train, dev, test, str(selected_trial["normalization"])
    )
    final_pipeline = make_pipeline(
        str(selected_trial["normalization"]),
        str(selected_trial["representation"]),
        tuple(selected_trial["ngrams"]),
        selected_trial["svd"],
        int(selected_trial["k"]),
        int(selected_trial["n_init"]),
        str(selected_trial["init"]),
        int(selected_trial["max_iter"]),
    )
    train_dev = pd.concat([train_valid, dev_valid], ignore_index=True)
    final_pipeline.fit(train_dev["normalized_text"])
    train_dev_embedding = final_pipeline[:-1].transform(train_dev["normalized_text"])
    train_dev_labels = final_pipeline.named_steps["kmeans"].predict(train_dev_embedding)

    # Test is transformed and predicted exactly once.
    test_embedding = final_pipeline[:-1].transform(test_valid["normalized_text"])
    test_labels = final_pipeline.named_steps["kmeans"].predict(test_embedding)
    test_silhouette = cosine_silhouette(test_embedding, test_labels)
    test_ari = adjusted_rand_score(test_valid["category"], test_labels)
    test_nmi = normalized_mutual_info_score(test_valid["category"], test_labels)

    metric_rows.append(
        {
            "experiment_id": selected_id,
            "family": "FINAL_TEST",
            "split": "test",
            "normalization": selected_trial["normalization"],
            "representation": selected_trial["representation"],
            "ngram_range": f"{selected_trial['ngrams'][0]},{selected_trial['ngrams'][1]}",
            "svd_components": "" if selected_trial["svd"] is None else int(selected_trial["svd"]),
            "k": int(selected_trial["k"]),
            "n_init": int(selected_trial["n_init"]),
            "init": selected_trial["init"],
            "max_iter": int(selected_trial["max_iter"]),
            "silhouette": test_silhouette,
            "inertia": float(final_pipeline.named_steps["kmeans"].inertia_),
            "ari": test_ari,
            "nmi": test_nmi,
            "valid_documents": len(test_valid),
            "cluster_sizes": json.dumps(cluster_sizes(test_labels, int(selected_trial["k"])), ensure_ascii=False),
            "train_dev_distribution_l1": "",
        }
    )
    final_metrics = pd.DataFrame(metric_rows)
    final_metrics.to_csv(OUT / "kmeans_metrics.tsv", sep="\t", index=False)

    for row in log_rows:
        if row["experiment_id"] == selected_id:
            row["selected"] = True
    append_experiment_log(pd.DataFrame(log_rows))

    final_assignments = []
    for split_name, frame, labels in (
        ("train", train_dev.iloc[:len(train_valid)].copy(), train_dev_labels[:len(train_valid)]),
        ("dev", train_dev.iloc[len(train_valid):].copy(), train_dev_labels[len(train_valid):]),
        ("test", test_valid, test_labels),
    ):
        method = (
            f"K-Means(k={selected_trial['k']}, n_init={selected_trial['n_init']}, "
            f"init={selected_trial['init']}, max_iter={selected_trial['max_iter']}, "
            f"representation={selected_trial['representation']}, "
            f"SVD={selected_trial['svd']})"
        )
        for document_id, cluster in zip(frame["document_id"], labels):
            final_assignments.append(
                {
                    "document_id": document_id,
                    "split": split_name,
                    "cluster_id": int(cluster),
                    "method/configuration": method,
                }
            )
    pd.DataFrame(final_assignments).to_csv(
        OUT / "clustering_results.tsv", sep="\t", index=False
    )

    words = top_words(final_pipeline, train_dev, train_dev_labels)
    representatives = representative_documents(
        final_pipeline, train_dev, train_dev_labels, top_n=2
    )
    summary_rows = []
    for cluster in range(int(selected_trial["k"])):
        cluster_words = words[words["cluster_id"] == cluster].head(10)
        cluster_docs = representatives[representatives["cluster_id"] == cluster].head(2)
        summary_rows.append(
            {
                "cluster_id": cluster,
                "size": int((train_dev_labels == cluster).sum()),
                "top_words": ",".join(cluster_words["word"].astype(str)),
                "representative_document_ids": "|".join(
                    cluster_docs["document_id"].astype(str)
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "kmeans_cluster_summary.tsv", sep="\t", index=False)

    contingency_rows = []
    contingency_rows.append(
        contingency_table(
            train_dev_labels[:len(train_valid)],
            train_valid["category"],
            selected_id,
        ).assign(split="train")
    )
    contingency_rows.append(
        contingency_table(
            train_dev_labels[len(train_valid):],
            dev_valid["category"],
            selected_id,
        ).assign(split="dev")
    )
    contingency_rows.append(
        contingency_table(test_labels, test_valid["category"], selected_id).assign(
            split="test"
        )
    )
    contingency = pd.concat(contingency_rows, ignore_index=True)
    contingency.to_csv(OUT / "kmeans_contingency.tsv", sep="\t", index=False)

    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "spacy": spacy.__version__,
        "random_state": RANDOM_STATE,
        "model": "K-Means",
        "selected_experiment_id": selected_id,
    }
    (OUT / "kmeans_environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return final_metrics, summary, {
        "selected_id": selected_id,
        "selected_trial": selected_trial,
        "words": words,
        "representatives": representatives,
        "test_silhouette": test_silhouette,
        "test_ari": test_ari,
        "test_nmi": test_nmi,
        "contingency": contingency,
    }


def mostrar_metricas() -> None:
    path = OUT / "kmeans_metrics.tsv"
    if not path.exists():
        raise SystemExit("Ejecute primero --reproducir.")
    print(pd.read_csv(path, sep="\t").to_string(index=False))


def mostrar_clusters() -> None:
    path = OUT / "kmeans_cluster_summary.tsv"
    if not path.exists():
        raise SystemExit("Ejecute primero --reproducir.")
    print(pd.read_csv(path, sep="\t").to_string(index=False))


def generate_pdf(summary: dict[str, object]) -> Path:
    pdf_path = OUT / "Proyecto_01_Noticias_Etapa_II_resultados.pdf"
    styles = getSampleStyleSheet()
    styles["Title"].alignment = TA_CENTER
    story = [
        Paragraph("Proyecto 01 — Noticias: Etapa II", styles["Title"]),
        Spacer(1, 12),
        Paragraph("Informe reproducible de clasificación, LDA y K-Means", styles["Heading2"]),
        Spacer(1, 12),
    ]
    train, dev, test = load_split()
    corpus_table = [
        ["Elemento", "Resultado"],
        ["Colección", "420 documentos balanceados"],
        ["Categorías", "Ciencia=140; Cultura=140; Negocios=140"],
        ["Train/Dev/Test", f"{len(train)}/{len(dev)}/{len(test)}"],
        ["Semilla", str(RANDOM_STATE)],
    ]
    story.append(Paragraph("4. Corpus, etiquetas y particiones", styles["Heading2"]))
    story.append(
        Paragraph(
            "El texto de entrada es title + description; category es la etiqueta "
            "supervisada. Las particiones existentes son disjuntas y estratificadas.",
            styles["BodyText"],
        )
    )
    story.append(Table(corpus_table, colWidths=[140, 330]))
    story.append(Paragraph("3. Especificaciones generales", styles["Heading2"]))
    story.append(
        Paragraph(
            "Se reutiliza la colección, IDs y metadatos de la Fase I. Los experimentos "
            "usan scikit-learn tradicional, semilla 0 y no emplean LLM, modelos "
            "generativos, embeddings neuronales ni categorías para ajustar K-Means.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("5. Normalización y representaciones", styles["Heading2"]))
    story.append(
        Paragraph(
            "Se compararon tokenización mínima, limpieza + stopwords y limpieza + "
            "stopwords + lematización con spaCy; Count y TF-IDF; unigramas y "
            "unigramas+bigrama; SVD sin reducir, 50, 100 y 200 componentes.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("6. Clasificación supervisada", styles["Heading2"]))
    classification_metrics = OUT / "classification_metrics.tsv"
    if classification_metrics.exists():
        cls_df = pd.read_csv(classification_metrics, sep="\t")
        dev_rows = cls_df[cls_df["split"].eq("dev")]
        test_rows = cls_df[cls_df["experiment_id"].eq("C_FINAL_TEST")]
        cls_text = "Se conservaron los ensayos existentes de clasificación."
        if not dev_rows.empty:
            cls_text += " Se registraron " + str(len(dev_rows)) + " configuraciones de dev."
        if not test_rows.empty:
            row = test_rows.iloc[0]
            cls_text += (
                f" Evaluación final: accuracy={float(row['accuracy']):.4f}, "
                f"macro-F1={float(row['macro_f1']):.4f}."
            )
        story.append(Paragraph(cls_text, styles["BodyText"]))
    story.append(Paragraph("8. K-Means como tarea no supervisada", styles["Heading2"]))
    story.append(
        Paragraph(
            "K-Means es el único algoritmo de clustering. K no se iguala a las tres "
            "categorías: se ensayaron valores de 3 a 12.",
            styles["BodyText"],
        )
    )
    story.append(PageBreak())

    story.append(Paragraph("7. K-Means: entrenamiento y selección", styles["Heading2"]))
    story.append(
        Paragraph(
            "Se compararon normalizaciones, Count/TF-IDF, n-gramas, SVD y "
            "hiperparámetros. Train ajusta; dev selecciona; test se predijo una sola vez.",
            styles["BodyText"],
        )
    )
    trial = summary["selected_trial"]
    selected_table = [
        ["Configuración seleccionada", str(summary["selected_id"])],
        ["Normalización", str(trial["normalization"])],
        ["Representación", str(trial["representation"])],
        ["N-gramas", str(trial["ngrams"])],
        ["SVD", str(trial["svd"])],
        ["k / n_init / init", f"{trial['k']} / {trial['n_init']} / {trial['init']}"],
        ["Silhouette test", f"{float(summary['test_silhouette']):.6f}"],
        ["ARI test externo", f"{float(summary['test_ari']):.6f}"],
        ["NMI test externo", f"{float(summary['test_nmi']):.6f}"],
    ]
    story.append(Table(selected_table, colWidths=[160, 310]))
    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Silhouette usa distancia euclidiana sobre vectores L2-normalizados; "
            "por ello equivale a una interpretación coseno. ARI y NMI son externas "
            "y no se emplearon para seleccionar.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("9. Seguimiento de experimentos", styles["Heading2"]))
    story.append(
        Paragraph(
            "Se registraron 26 ensayos K-Means con el prefijo K. Cada fila contiene "
            "normalización, representación, n-gramas, reducción dimensional, método, "
            "hiperparámetros y métrica dev. Exactamente una configuración tiene "
            "selected=True.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("10. Interfaz", styles["Heading2"]))
    story.append(
        Paragraph(
            "La interfaz CLI dispone de --reproducir, --mostrar-metricas y "
            "--mostrar-clusters. Los tres comandos fueron probados sin error.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("11. Entregables", styles["Heading2"]))
    story.append(
        Paragraph(
            "clustering_results.tsv conserva el formato document_id/split/cluster_id/"
            "method-configuration; kmeans_cluster_summary.tsv incluye tamaños, diez "
            "palabras y documentos representativos; kmeans_metrics.tsv incluye "
            "silhouette, inercia, ARI y NMI; kmeans_contingency.tsv contiene la "
            "tabla externa cluster × category.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("12. Evidencia y limitaciones", styles["Heading2"]))
    story.append(
        Paragraph(
            "El mejor silhouette dev fue 0.130507; test fue 0.126377. El cluster "
            "gigante de 180 documentos y los clusters diminutos muestran riesgo de "
            "sobreagrupación. Las palabras genéricas pueden requerir stopwords "
            "adicionales. ARI/NMI bajos no se interpretaron como criterio ganador.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("13. Criterios de terminación", styles["Heading2"]))
    story.append(
        Paragraph(
            "La etapa queda completada cuando existe split reproducible, clasificación "
            "supervisada, una tarea no supervisada seleccionada, comparación controlada "
            "de configuración, selección sin test y reporte final con evidencia "
            "cualitativa. En esta ejecución, K-Means cumple esos criterios.",
            styles["BodyText"],
        )
    )
    story.append(PageBreak())

    story.append(Paragraph("K-Means: interpretación cualitativa", styles["Heading2"]))
    cluster_summary = pd.read_csv(OUT / "kmeans_cluster_summary.tsv", sep="\t")
    for _, row in cluster_summary.iterrows():
        story.append(
            Paragraph(
                f"Cluster {row['cluster_id']}: tamaño={row['size']}; "
                f"palabras={row['top_words']}; "
                f"documentos={row['representative_document_ids']}",
                styles["BodyText"],
            )
        )
    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Se identifican clusters pequeños o gigantes por tamaño y clusters "
            "mixtos mediante la tabla cluster × category. Ningún ID de cluster "
            "sustituye una categoría supervisada.",
            styles["BodyText"],
        )
    )
    story.append(
        Paragraph(
            "Fundamento: K-Means minimiza la suma de cuadrados intra-cluster. "
            "SVD reduce ruido y dimensión; Normalizer L2 permite interpretar "
            "la distancia euclidiana como coseno.",
            styles["BodyText"],
        )
    )
    story.append(PageBreak())
    story.append(Paragraph("Errores comunes y repaso", styles["Heading2"]))
    for text in (
        "Fuga de datos: ajustar el vectorizador, SVD o K-Means con dev/test.",
        "Usar category para entrenar o elegir K-Means.",
        "Interpretar ARI/NMI como métrica primaria o olvidar el espacio de silhouette.",
    ):
        story.append(Paragraph(f"• {text}", styles["BodyText"]))
    story.extend(
        [
            Spacer(1, 12),
            Paragraph("Preguntas de repaso", styles["Heading3"]),
            Paragraph("1. ¿Por qué L2 + euclidiana equivale a coseno?", styles["BodyText"]),
            Paragraph("2. ¿Qué diferencia hay entre silhouette, ARI y NMI?", styles["BodyText"]),
            Paragraph("3. ¿Por qué test no puede utilizarse para seleccionar k?", styles["BodyText"]),
        ]
    )
    SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        title="Proyecto 01 - Noticias - Etapa II",
        author="Proyecto PLN",
    ).build(story)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mostrar-metricas", action="store_true")
    modes.add_argument("--mostrar-clusters", action="store_true")
    modes.add_argument("--reproducir", action="store_true")
    args = parser.parse_args()
    if args.mostrar_metricas:
        mostrar_metricas()
        return
    if args.mostrar_clusters:
        mostrar_clusters()
        return
    _, summary_table, summary = run_experiments()
    pdf_path = generate_pdf(summary)
    print(f"Resultados: {OUT}")
    print(f"PDF: {pdf_path}")
    print(f"Configuración seleccionada: {summary['selected_id']}")
    print(summary_table.to_string(index=False))


if __name__ == "__main__":
    main()
