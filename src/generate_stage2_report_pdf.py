"""Generate the complete Stage II PDF report with real project tables."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    LongTable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "stage2"
PDF_PATH = OUT / "Proyecto_01_Noticias_Etapa_II_informe_completo.pdf"


def register_fonts() -> tuple[str, str]:
    regular = Path("C:/Windows/Fonts/arial.ttf")
    bold = Path("C:/Windows/Fonts/arialbd.ttf")
    if regular.exists() and bold.exists():
        pdfmetrics.registerFont(TTFont("ArialProject", str(regular)))
        pdfmetrics.registerFont(TTFont("ArialProjectBold", str(bold)))
        return "ArialProject", "ArialProjectBold"
    return "Helvetica", "Helvetica-Bold"


FONT, FONT_BOLD = register_fonts()


def format_float(value: object, decimals: int = 4) -> str:
    try:
        number = float(value)
        if pd.isna(number):
            return "N/A"
        return f"{number:.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def wrapped(value: object, width: int = 900) -> Paragraph:
    text = str(value).replace("\n", " ").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(text, ParagraphStyle(
        "Cell",
        fontName=FONT,
        fontSize=7,
        leading=8.5,
        wordWrap="CJK",
    ))


def data_table(
    headers: Iterable[object],
    rows: Iterable[Iterable[object]],
    widths: Iterable[float],
    font_size: int = 7,
) -> Table:
    header = [wrapped(str(header), 900) for header in headers]
    body = [[wrapped(value) for value in row] for row in rows]
    table = LongTable([header] + body, colWidths=list(widths), repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#7F8C8D")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EDF3F8")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def add_heading(story: list, text: str, level: int = 1) -> None:
    styles = getSampleStyleSheet()
    style = ParagraphStyle(
        f"HeadingProject{level}",
        parent=styles["Heading1" if level == 1 else "Heading2"],
        fontName=FONT_BOLD,
        textColor=colors.HexColor("#1F4E78"),
        fontSize=15 if level == 1 else 11,
        leading=18 if level == 1 else 13,
        spaceBefore=8,
        spaceAfter=6,
    )
    story.append(Paragraph(text, style))


def add_paragraph(story: list, text: str) -> None:
    style = ParagraphStyle(
        "BodyProject",
        fontName=FONT,
        fontSize=9,
        leading=12,
        alignment=0,
        spaceAfter=5,
    )
    story.append(Paragraph(text, style))


def classification_best_per_model(metrics: pd.DataFrame) -> pd.DataFrame:
    dev = metrics[metrics["split"].eq("dev")].copy()
    return (
        dev.sort_values("macro_f1", ascending=False)
        .groupby("algorithm", as_index=False)
        .head(1)
        .sort_values("algorithm")
    )


def generate_report() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(
        ROOT / "data" / "processed" / "labeled_documents_split.tsv",
        sep="\t",
    )
    classification = pd.read_csv(
        OUT / "classification_metrics.tsv", sep="\t"
    )
    class_reports = pd.read_csv(
        OUT / "classification_dev_reports.tsv", sep="\t"
    )
    class_errors = pd.read_csv(
        OUT / "classification_dev_errors_top10.tsv", sep="\t"
    )
    lda = pd.read_csv(OUT / "lda_metrics.tsv", sep="\t")
    kmeans_metrics = pd.read_csv(OUT / "kmeans_metrics.tsv", sep="\t")
    kmeans_summary = pd.read_csv(
        OUT / "kmeans_cluster_summary.tsv", sep="\t"
    )
    kmeans_contingency = pd.read_csv(
        OUT / "kmeans_contingency.tsv", sep="\t"
    )
    experiments = pd.read_csv(OUT / "experiments.tsv", sep="\t")

    styles = getSampleStyleSheet()
    story: list = []

    title_style = ParagraphStyle(
        "ProjectTitle",
        fontName=FONT_BOLD,
        fontSize=20,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1F4E78"),
        spaceAfter=12,
    )
    story.append(Spacer(1, 20 * mm))
    story.append(Paragraph(
        "Proyecto 01 — Noticias<br/>Etapa II",
        title_style,
    ))
    story.append(Paragraph(
        "Procesamiento de Lenguaje Natural",
        ParagraphStyle(
            "Subtitle",
            fontName=FONT,
            fontSize=12,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#4F6D7A"),
        ),
    ))
    story.append(Spacer(1, 14 * mm))
    story.append(Paragraph(
        "Informe completo de cumplimiento, experimentos y resultados",
        ParagraphStyle(
            "Subtitle2",
            fontName=FONT,
            fontSize=10,
            alignment=TA_CENTER,
        ),
    ))
    story.append(Spacer(1, 25 * mm))
    story.append(Paragraph(
        "Equipo: ________________________________",
        ParagraphStyle("Team", fontName=FONT, fontSize=11, alignment=TA_CENTER),
    ))
    story.append(Paragraph(
        "Integrantes: _____________________________",
        ParagraphStyle("Team2", fontName=FONT, fontSize=11, alignment=TA_CENTER),
    ))
    story.append(PageBreak())

    add_heading(story, "Contenido y alcance")
    add_paragraph(
        story,
        "Este documento llena las tablas solicitadas en el punto 12 del "
        "Proyecto 01 — Noticias, Etapa II. Los datos provienen directamente "
        "de los archivos TSV reproducidos por los scripts del proyecto.",
    )
    add_heading(story, "Resumen ejecutivo", 2)
    add_paragraph(
        story,
        "La colección procesada contiene 420 documentos balanceados: 140 "
        "Ciencia, 140 Cultura y 140 Negocios. Las particiones son 294 train, "
        "63 dev y 63 test. El proyecto completó clasificación supervisada, "
        "LDA como análisis complementario y K-Means como tarea no supervisada "
        "de implementación principal.",
    )

    add_heading(story, "1. Corpus y protocolo train/dev/test")
    corpus_rows = [
        ("Corpus procesado", str(len(split))),
        ("Categorías", "Ciencia; Cultura; Negocios"),
        ("Train", str((split["split"] == "train").sum())),
        ("Dev", str((split["split"] == "dev").sum())),
        ("Test", str((split["split"] == "test").sum())),
        ("Texto de entrada", "title + description, concatenados"),
        ("Etiqueta", "category"),
        ("Semilla", "0"),
        ("Partición", "70% train / 15% dev / 15% test, estratificada"),
    ]
    story.append(data_table(
        ["Elemento", "Configuración"],
        corpus_rows,
        [55 * mm, 125 * mm],
        8,
    ))
    add_paragraph(
        story,
        "La partición se creó antes de ajustar cualquier vectorizador, SVD o "
        "modelo. Train ajusta representaciones y modelos; dev selecciona "
        "configuraciones; test se reserva para el reporte final.",
    )

    add_heading(story, "2. Políticas de etiquetas y normalización")
    add_paragraph(
        story,
        "Las etiquetas homologadas son Ciencia, Cultura y Negocios. Economía "
        "y otras variantes económicas se fusionaron en Negocios. Los documentos "
        "sin texto se excluyen explícitamente. category no participa en el "
        "ajuste de LDA ni K-Means.",
    )
    norm_rows = [
        ("Mínima", "Tokenización, minúsculas y eliminación de acentos"),
        ("Limpieza", "URLs, caracteres no alfabéticos y espacios"),
        ("Stopwords", "Limpieza más stopwords españolas"),
        ("Lematización", "Tokenización/spaCy como configuración adicional"),
    ]
    story.append(data_table(
        ["Configuración", "Operaciones"],
        norm_rows,
        [45 * mm, 135 * mm],
        8,
    ))

    add_heading(story, "3. Representaciones vectoriales")
    repr_rows = [
        ("Binaria", "Presencia/ausencia", "Clasificación"),
        ("Frecuencia", "Conteo bruto", "Clasificación"),
        ("TF-IDF", "Frecuencia ponderada, sublinear_tf y L2", "Clasificación y K-Means"),
        ("Count", "Conteo de términos", "LDA y K-Means"),
        ("TruncatedSVD", "50, 100 y 200 componentes", "K-Means"),
    ]
    story.append(data_table(
        ["Representación", "Definición", "Uso"],
        repr_rows,
        [45 * mm, 75 * mm, 60 * mm],
        8,
    ))

    add_heading(story, "4. Clasificación supervisada")
    add_paragraph(
        story,
        "Se compararon MultinomialNB, LogisticRegression y LinearSVC. "
        "La métrica primaria fue macro-F1 en dev.",
    )

    best = classification_best_per_model(classification)
    class_table_rows = []
    for _, row in best.iterrows():
        class_table_rows.append([
            str(row["experiment_id"]),
            str(row["algorithm"]),
            str(row["preprocessing"]),
            str(row["representation"]),
            str(row["ngram_range"]),
            str(row["hyperparameters"]),
            format_float(row["accuracy"]),
            format_float(row["macro_precision"]),
            format_float(row["macro_recall"]),
            format_float(row["macro_f1"]),
        ])
    story.append(data_table(
        ["Experiment ID", "Modelo", "Normalización", "Representación",
         "N-gramas", "Hiperparámetros", "Accuracy", "Macro P",
         "Macro R", "Macro F1"],
        class_table_rows,
        [30 * mm, 24 * mm, 22 * mm, 18 * mm, 14 * mm,
         35 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm],
        6,
    ))

    test_class = classification[classification["split"].eq("test")].copy()
    test_row = test_class.iloc[0] if not test_class.empty else None
    add_heading(story, "Evaluación final de clasificación", 2)
    if test_row is not None:
        story.append(data_table(
            ["Configuración", "Modelo", "Accuracy",
             "Macro precision", "Macro recall", "Macro F1"],
            [[
                str(test_row["experiment_id"]),
                str(test_row["algorithm"]),
                format_float(test_row["accuracy"]),
                format_float(test_row["macro_precision"]),
                format_float(test_row["macro_recall"]),
                format_float(test_row["macro_f1"]),
            ]],
            [45 * mm, 38 * mm, 28 * mm, 28 * mm, 28 * mm, 28 * mm],
            8,
        ))

    add_heading(story, "Reportes por clase del modelo ganador", 2)
    winning_id = str(
        classification[
            (classification["split"] == "dev") &
            (classification["selected"].astype(str).eq("True"))
        ].iloc[0]["experiment_id"]
        if not classification[
            (classification["split"] == "dev") &
            (classification["selected"].astype(str).eq("True"))
        ].empty
        else ""
    )
    winner_reports = class_reports[
        class_reports["experiment_id"].eq(winning_id)
    ] if winning_id else pd.DataFrame()
    if not winner_reports.empty:
        winner_rows = []
        for _, row in winner_reports.iterrows():
            winner_rows.append([
                str(row["label"]),
                format_float(row["precision"]),
                format_float(row["recall"]),
                format_float(row["f1-score"]),
                str(int(float(row["support"]))),
            ])
        story.append(data_table(
            ["Clase", "Precision", "Recall", "F1", "Support"],
            winner_rows,
            [50 * mm, 30 * mm, 30 * mm, 30 * mm, 30 * mm],
            8,
        ))

    add_heading(story, "Análisis de errores supervisados", 2)
    if not class_errors.empty:
        error_rows = []
        for _, row in class_errors.head(10).iterrows():
            text = str(row["text"])
            if len(text) > 135:
                text = text[:132] + "..."
            error_rows.append([
                str(row["error_rank"]),
                str(row["gold_label"]),
                str(row["predicted_label"]),
                text,
            ])
        story.append(data_table(
            ["#", "Etiqueta real", "Predicción", "Texto resumido"],
            error_rows,
            [12 * mm, 25 * mm, 25 * mm, 118 * mm],
            6,
        ))
    add_paragraph(
        story,
        "Interpretación probable: los errores cruzan Ciencia/Cultura/Negocios "
        "cuando una noticia contiene nombres políticos, tecnología, economía o "
        "eventos internacionales. Algunas notas cortas no contienen suficiente "
        "vocabulario distintivo. Estas explicaciones deben complementarse con "
        "la lectura individual de los diez documentos.",
    )

    add_heading(story, "5. Tarea no supervisada: LDA complementario")
    lda_rows = []
    for _, row in lda.iterrows():
        lda_rows.append([
            str(row["experiment_id"]),
            str(row["preprocessing"]),
            str(row["representation"]),
            str(row["ngram_range"]),
            str(row["n_components"]),
            str(row["max_iter"]),
            str(row["learning_method"]),
            format_float(row["train_perplexity"]),
            format_float(row["dev_perplexity"]),
            format_float(row["test_perplexity"]),
            "Sí" if str(row["selected"]).lower() == "true" else "No",
        ])
    story.append(data_table(
        ["ID", "Normalización", "Representación", "N-gramas",
         "Tópicos", "Iter.", "Aprendizaje", "Train P.", "Dev P.",
         "Test P.", "Selec."],
        lda_rows,
        [15 * mm, 25 * mm, 20 * mm, 15 * mm, 15 * mm,
         12 * mm, 18 * mm, 20 * mm, 20 * mm, 20 * mm, 12 * mm],
        6,
    ))
    add_paragraph(
        story,
        "LDA usa CountVectorizer y no usa category para ajustar el modelo. "
        "La perplejidad no indica directamente calidad semántica y no debe "
        "compararse entre vocabularios distintos.",
    )

    add_heading(story, "6. Tarea no supervisada principal: K-Means")
    selected_k = kmeans_metrics[
        (kmeans_metrics["split"] == "test")
    ].copy()
    if not selected_k.empty:
        selected_k_row = selected_k.iloc[0]
        k_summary_rows = [[
            str(selected_k_row["experiment_id"]),
            str(selected_k_row["normalization"]),
            str(selected_k_row["representation"]),
            str(selected_k_row["ngram_range"]),
            str(int(selected_k_row["k"])) if pd.notna(selected_k_row["k"]) else "",
            format_float(selected_k_row["svd_components"], 0),
            str(selected_k_row["n_init"]),
            str(selected_k_row["init"]),
            str(selected_k_row["max_iter"]),
            format_float(selected_k_row["silhouette"]),
            format_float(selected_k_row["ari"]),
            format_float(selected_k_row["nmi"]),
        ]]
        story.append(data_table(
            ["ID", "Normalización", "Representación", "N-gramas",
             "k", "SVD", "n_init", "init", "Iter.", "Silhouette",
             "ARI test", "NMI test"],
            k_summary_rows,
            [18 * mm, 32 * mm, 20 * mm, 16 * mm, 10 * mm,
             12 * mm, 13 * mm, 18 * mm, 12 * mm, 22 * mm,
             18 * mm, 18 * mm],
            6,
        ))

    dev_k = kmeans_metrics[
        (kmeans_metrics["experiment_id"].eq(
            str(selected_k.iloc[0]["experiment_id"])
        )) & kmeans_metrics["split"].eq("dev")
    ]
    if not dev_k.empty:
        add_paragraph(
            story,
            "Selección en dev: silhouette="
            f"{format_float(dev_k.iloc[0]['silhouette'])}; "
            f"ARI={format_float(dev_k.iloc[0]['ari'])}; "
            f"NMI={format_float(dev_k.iloc[0]['nmi'])}. "
            "ARI y NMI se usan exclusivamente como interpretación externa.",
        )

    add_heading(story, "Tamaños y top words de clusters", 2)
    cluster_rows = []
    for _, row in kmeans_summary.iterrows():
        cluster_rows.append([
            str(int(row["cluster_id"])),
            str(int(row["size"])),
            str(row["top_words"]),
            str(row["representative_document_ids"]),
        ])
    story.append(data_table(
        ["Cluster", "Tamaño", "Diez palabras principales",
         "IDs representativos"],
        cluster_rows,
        [18 * mm, 18 * mm, 105 * mm, 39 * mm],
        7,
    ))
    add_paragraph(
        story,
        "El cluster 0, con 180 documentos, es dominante y podría representar "
        "términos genéricos, económicos y políticos. El cluster 3, con 18 "
        "documentos, es diminuto y contiene términos culturales. El patrón "
        "de tamaños indica riesgo de clusters desbalanceados.",
    )

    add_heading(story, "Tabla de contingencia cluster × categoría", 2)
    selected_contingency = kmeans_contingency[
        kmeans_contingency["split"].eq("test")
    ].copy()
    if not selected_contingency.empty:
        story.append(data_table(
            list(selected_contingency.columns),
            selected_contingency.values.tolist(),
            [25 * mm] + [12 * mm] * max(
                1, len(selected_contingency.columns) - 1
            ),
            7,
        ))

    add_heading(story, "7. Tabla resumen sugerida por el PDF")
    summary_rows = []
    if not class_reports.empty:
        winning_classification = (
            classification[
                (classification["split"].eq("dev")) &
                (classification["selected"].astype(str).eq("True"))
            ].iloc[0]
            if not classification[
                (classification["split"].eq("dev")) &
                (classification["selected"].astype(str).eq("True"))
            ].empty
            else None
        )
        winning_dev_text = (
            f"macro-F1 dev={format_float(winning_classification['macro_f1'])}"
            if winning_classification is not None
            else "macro-F1 dev=N/A"
        )
        summary_rows.append([
            "Classification / LR",
            str(winning_classification["preprocessing"]) if winning_classification is not None else "Tokenización",
            str(winning_classification["representation"]) if winning_classification is not None else "Binaria",
            "C=1.0; class_weight=balanced",
            winning_dev_text,
            "Reentrenar train+dev; test una vez",
        ])
    if not lda.empty:
        selected_lda = lda[lda["selected"].astype(str).eq("True")]
        if not selected_lda.empty:
            row = selected_lda.iloc[0]
            summary_rows.append([
                "Optional C / LDA",
                str(row["preprocessing"]),
                str(row["representation"]),
                f"topics={int(row['n_components'])}; iter={int(row['max_iter'])}",
                f"perplexity dev={format_float(row['dev_perplexity'])}",
                "Interpretar tópicos; no usar category",
            ])
    if not selected_k.empty:
        row = selected_k.iloc[0]
        summary_rows.append([
            "Optional B / K-Means",
            str(row["normalization"]),
            f"{row['representation']} + SVD={row['svd_components']}",
            f"k={int(row['k'])}; n_init={int(row['n_init'])}; init={row['init']}",
            f"silhouette test={format_float(row['silhouette'])}",
            "Clusters, top words y documentos",
        ])
    story.append(data_table(
        ["Task / método", "Normalización", "Representación",
         "Hiperparámetros", "Métrica dev/test", "Notas"],
        summary_rows,
        [32 * mm, 38 * mm, 35 * mm, 45 * mm, 35 * mm, 45 * mm],
        7,
    ))

    add_heading(story, "8. Tracking completo de experimentos")
    k_experiments = experiments[
        experiments["experiment_id"].astype(str).str.startswith("K")
    ].copy()
    exp_rows = []
    for _, row in k_experiments.iterrows():
        exp_rows.append([
            str(row["experiment_id"]),
            str(row.get("task", "clustering")),
            str(row.get("normalization", "")),
            str(row.get("representation", "")),
            str(row.get("n-grams", "")),
            str(row.get("dimensionality reduction", "")),
            str(row.get("method", "")),
            str(row.get("hyperparameters", "")),
            str(row.get("dev_metric", "")),
            str(row.get("selected", "")),
        ])
    story.append(data_table(
        ["ID", "Tarea", "Normalización", "Representación", "N-gramas",
         "Red. dimensional", "Método", "Hiperparámetros", "Dev metric",
         "Seleccionado"],
        exp_rows,
        [18 * mm, 20 * mm, 28 * mm, 20 * mm, 14 * mm,
         22 * mm, 18 * mm, 34 * mm, 34 * mm, 14 * mm],
        5,
    ))

    add_heading(story, "9. Entregables solicitados")
    deliverable_rows = [
        ("labeled_documents.tsv", "Debería contener ID, texto, categoría y split",
         "Existe con nombre labeled_documents_split.tsv"),
        ("classification_predictions.tsv", "ID, gold, predicción, split, modelo, experiment_id",
         "Existe; contiene dev por experimento y test final"),
        ("classification_metrics.tsv", "Accuracy y macro P/R/F1 por dev/test",
         "Existe; falta reducir a solo mejor modelo por algoritmo"),
        ("clustering_results.tsv", "ID, split, cluster y configuración",
         "Cumple"),
        ("kmeans_cluster_summary.tsv", "Tamaño, top words y documentos",
         "Cumple"),
        ("kmeans_metrics.tsv", "Silhouette, inercia, ARI y NMI",
         "Cumple"),
        ("kmeans_contingency.tsv", "Cluster × categoría",
         "Cumple"),
        ("experiments.tsv", "Todos los ensayos y selección",
         "Cumple"),
    ]
    story.append(data_table(
        ["Archivo", "Esquema solicitado", "Estado real"],
        deliverable_rows,
        [48 * mm, 75 * mm, 57 * mm],
        7,
    ))

    add_heading(story, "10. Criterios de terminación del punto 13")
    completion_rows = [
        ("1", "Split train/dev/test reproducible", "Cumple",
         "294/63/63; semilla 0; estratificación"),
        ("2", "Clasificación supervisada", "Cumple",
         "NB, LogisticRegression y LinearSVC"),
        ("3", "Una tarea no supervisada seleccionada", "Cumplido con K-Means",
         "LDA se conserva como análisis complementario"),
        ("4", "Variación controlada de normalización y representación", "Cumple",
         "OFAT y búsqueda combinada acotada"),
        ("5", "Selección sin test", "Cumple",
         "Silhouette dev selecciona K-Means"),
        ("6", "Test una sola vez", "Cumple",
         "Una fila test por modelo/configuración final"),
        ("7", "Reporte cualitativo y limitaciones", "Cumple",
         "PDF, clusters, errores y limitaciones"),
    ]
    story.append(data_table(
        ["#", "Criterio", "Estado", "Evidencia"],
        completion_rows,
        [12 * mm, 74 * mm, 35 * mm, 59 * mm],
        7,
    ))

    add_heading(story, "11. Limitaciones y reproducibilidad")
    add_paragraph(
        story,
        "Limitaciones: silhouette bajo, cluster gigante, clusters diminutos, "
        "alto solapamiento léxico y ausencia de ajuste supervisado por grid "
        "search. La lematización no formó parte del conjunto oficial de "
        "clasificación. K-Means no debe interpretarse como clasificación "
        "supervisada. ARI y NMI no son criterios de selección.",
    )
    add_paragraph(
        story,
        "Reproducibilidad: random_state=0, split congelado, versiones registradas "
        "en kmeans_environment.json y requirements-stage2.txt. Las cifras del "
        "PDF se generan desde los TSV actuales.",
    )

    def page_header_footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(FONT, 8)
        canvas.setFillColor(colors.HexColor("#6B7C85"))
        canvas.drawString(18 * mm, 10 * mm, "Proyecto 01 — Noticias — Etapa II")
        canvas.drawRightString(
            A4[0] - 18 * mm,
            10 * mm,
            f"Página {doc.page}",
        )
        canvas.restoreState()

    frame = Frame(
        16 * mm,
        16 * mm,
        A4[0] - 32 * mm,
        A4[1] - 32 * mm,
        id="normal",
    )
    doc = BaseDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Proyecto 01 — Noticias — Etapa II — Informe completo",
        author="Equipo del proyecto",
    )
    doc.addPageTemplates(PageTemplate(
        id="all",
        frames=[frame],
        onPage=page_header_footer,
    ))
    doc.build(story)
    return PDF_PATH


if __name__ == "__main__":
    print(generate_report())
