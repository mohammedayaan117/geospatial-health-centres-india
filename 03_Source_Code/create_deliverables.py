"""Generate the assignment report and presentation from the reproducible pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptInches, Pt as PptPt

from pipeline import CLUSTER_FEATURES, PROJECT_ROOT, run_pipeline


REPORT_DIR = PROJECT_ROOT / "06_Project_Report"
PRESENTATION_DIR = PROJECT_ROOT / "07_Presentation"
VISUALIZATION_DIR = PROJECT_ROOT / "04_Visualizations"
REPORT_PATH = REPORT_DIR / "Mini_Project_Report.docx"
REPORT_PDF_PATH = REPORT_DIR / "Mini_Project_Report.pdf"
PRESENTATION_PATH = PRESENTATION_DIR / "Mini_Project_Presentation.pptx"
SOURCE_URL = "https://aikosh.indiaai.gov.in/home/datasets/all"


def _format_number(value: object, decimals: int = 2) -> str:
    if value is None:
        return "Not available"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return "Not available"
    return f"{number:,.{decimals}f}"


def _add_doc_table(document: Document, headers: list[str], rows: list[list[object]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for cell, header in zip(table.rows[0].cells, headers):
        cell.text = str(header)
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = str(value)


def _add_chart(document: Document, filename: str, caption: str) -> None:
    chart = VISUALIZATION_DIR / filename
    if not chart.is_file():
        return
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(chart), width=Inches(6.1))
    caption_paragraph = document.add_paragraph(caption, style="Caption")
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def create_report(result: dict[str, object]) -> None:
    raw = result["raw"]
    cleaned = result["cleaned"]
    audit = result["audit"]
    districts = result["districts"]
    statistics = result["statistics"]
    evaluation = result["evaluation"]
    profiles = result["cluster_profiles"]

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    document.styles["Normal"].font.name = "Aptos"
    document.styles["Normal"].font.size = Pt(10)

    title = document.add_heading("Data Science Mini Project", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph("Geospatial Analysis of Public Health Facilities in India")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].bold = True
    subtitle.runs[0].font.size = Pt(15)
    for line in [
        "Data Science (M23BCA503) - Assignment 2",
        "Maharaja Institute of Technology Mysore",
        "Department of Computer Science and Engineering (Artificial Intelligence)",
        "Team: Mohammed Ayaan (4MH24CA028) and Sudhanva S (4MH24CA053)",
    ]:
        paragraph = document.add_paragraph(line)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_page_break()

    document.add_heading("1. Executive summary", level=1)
    document.add_paragraph(
        f"This project analyzes {audit['input_rows']:,} source facility records. After exact "
        f"deduplication and geographic/location validation, {audit['retained_rows']:,} records "
        f"remain, aggregated into {len(districts):,} state-district groups. Five engineered "
        "district indicators are standardized and analyzed with K-Means. The requested K=3 "
        f"solution has silhouette {result['evaluation'].loc[result['evaluation']['K'].eq(3), 'Silhouette'].iloc[0]:.4f} "
        "and yields 491 Moderate Rural, 188 Referral-Deficient Rural, and 22 Urban Hubs groups. "
        "These labels are descriptive, not ground-truth health-system classes."
    )
    document.add_heading("2. Problem definition, source, and objectives", level=1)
    document.add_paragraph(
        "Problem statement: Public health facilities are distributed across districts with "
        "different rural/urban mixes and levels of primary and referral infrastructure. This "
        "project examines the distribution of supplied geocoded facility records, compares "
        "district facility hierarchy and rural share, and explores whether districts can be "
        "grouped using infrastructure indicators. The dataset and problem statement were "
        "verified and discussed with the faculty before implementation, as confirmed by the team."
    )
    document.add_paragraph(
        "Dataset: Geocoded Public Health Centres of India. Source workbook: "
        "DOC-20261101-WA0102.xlsx; the worksheet was converted to 01_Dataset/raw_dataset.csv. "
        f"AIKosh source catalogue: {SOURCE_URL}"
    )
    document.add_paragraph(
        "Objectives: (1) assess and prepare the supplied records; (2) summarize state-district "
        "facility and rural/urban patterns; (3) engineer primary/referral indicators; "
        "(4) visualize geographic and distributional patterns; and (5) explore and evaluate "
        "district groupings using unsupervised learning."
    )
    document.add_paragraph(
        f"Population and sample: the analysis population is the {len(raw):,} facility records "
        "in the supplied dataset snapshot. This is a census of records in that snapshot, not a "
        "random sample of every operating health facility, patient, or health service in India. "
        f"The filtered analytical set contains {len(cleaned):,} records in "
        f"{len(districts):,} state-district groups."
    )

    document.add_heading("3. Data preparation", level=1)
    _add_doc_table(
        document,
        ["Preparation item", "Observed result / action"],
        [
            ["Source rows", f"{audit['input_rows']:,}"],
            ["Exact duplicates", f"{audit['exact_duplicates_removed']:,} removed"],
            [
                "Facility Address",
                f"{int(raw['Facility Address'].notna().sum()):,} non-null; excluded",
            ],
            [
                "Nin_N",
                f"{int(raw['Nin_N'].isna().sum()):,} missing "
                f"({raw['Nin_N'].isna().mean() * 100:.2f}%); excluded",
            ],
            [
                "Coordinate and location filters",
                f"{audit['rows_removed_by_filters']:,} rows removed after deduplication",
            ],
            ["Retained records", f"{audit['retained_rows']:,}"],
            ["State-district groups", f"{len(districts):,}"],
        ],
    )
    document.add_heading("Source data types and missingness", level=2)
    type_rows = []
    for column in raw.columns:
        missing_count = int(raw[column].isna().sum())
        type_rows.append(
            [
                column,
                str(raw[column].dtype),
                f"{len(raw) - missing_count:,}",
                f"{missing_count:,}",
                f"{raw[column].isna().mean() * 100:.2f}%",
            ]
        )
    _add_doc_table(
        document,
        ["Column", "Inferred dtype", "Non-null", "Missing", "Missing %"],
        type_rows,
    )
    document.add_paragraph(
        "Coordinates are parsed as decimal degrees or supported DMS strings. Records are "
        "retained only for latitude 6-38 degrees N, longitude 68-98 degrees E, and Rural/Urban "
        "location categories. State and district are kept together as the aggregation key, so "
        "district names shared across states remain distinct. Remaining ratio NaNs caused by "
        "zero denominators are retained in the summary and median-imputed only for clustering."
    )

    document.add_heading("4. Statistical analysis", level=1)
    stats_rows = []
    for feature, row in statistics.iterrows():
        stats_rows.append(
            [
                feature,
                _format_number(row["mean"]),
                _format_number(row["median"]),
                _format_number(row["var"]),
                _format_number(row["std"]),
                _format_number(row["min"]),
                _format_number(row["max"]),
            ]
        )
    _add_doc_table(
        document,
        ["Feature", "Mean", "Median", "Variance", "Std. dev.", "Min", "Max"],
        stats_rows,
    )
    document.add_paragraph(
        "Total facilities per state-district group are right-skewed: the mean is 285.05, "
        "the median is 251, and the maximum is 1,164. The rural-share mean is 94.31% and "
        "median is 98.80%; the median indicates most groups are strongly rural while a smaller "
        "number of urban groups lower the mean. These statistics describe recorded facility "
        "counts, not population-adjusted access."
    )

    document.add_heading("5. Exploratory data analysis", level=1)
    document.add_paragraph(
        "The figures examine state totals, facility hierarchy, geographic point distribution, "
        "district facility-count distribution, and rural-share variation across district tiers. "
        "The hierarchy and facility-count distribution use logarithmic axes because the counts "
        "are strongly unequal. The geospatial plot is a coordinate scatter within a bounding box, "
        "not an administrative boundary map."
    )
    for filename, caption in [
        ("top_10_states.png", "Figure 1. Ten states with the highest retained facility counts."),
        ("facility_hierarchy.png", "Figure 2. Retained facility hierarchy on a logarithmic scale."),
        ("india_geospatial_scatter.png", "Figure 3. Filtered facility coordinates within India bounds."),
        ("district_facility_histogram.png", "Figure 4. Distribution of facilities per state-district group."),
        ("district_tier_boxplots.png", "Figure 5. Rural-share distributions across district-size tiers."),
    ]:
        _add_chart(document, filename, caption)
    document.add_paragraph(
        "The top retained state counts are Uttar Pradesh (24,048), Rajasthan (16,535), "
        "Maharashtra (13,759), Madhya Pradesh (12,962), and Karnataka (12,191). State totals "
        "should not be interpreted as per-capita service availability. IQR outlier flags are "
        "descriptive prompts for review, not errors unless independently verified."
    )
    q1, q3 = districts["Total_Facilities"].quantile([0.25, 0.75])
    iqr = q3 - q1
    outlier_threshold = q3 + 1.5 * iqr
    outlier_count = int((districts["Total_Facilities"] > outlier_threshold).sum())
    correlations = districts[
        [
            "Total_Facilities",
            "Primary_Count",
            "Secondary_Referral_Count",
            "Pct_Rural",
            "Referral_Ratio",
        ]
    ].corr()
    document.add_paragraph(
        f"Using the conventional 1.5 x IQR rule, {outlier_count} state-district groups are "
        f"high-count outlier candidates (upper threshold {outlier_threshold:.1f}; Q1={q1:.0f}, "
        f"Q3={q3:.0f}). These require contextual review and are not automatically erroneous."
    )
    _add_doc_table(
        document,
        ["Feature pair", "Pearson correlation"],
        [
            [
                "Total facilities vs. Primary_Count",
                f"{correlations.loc['Total_Facilities', 'Primary_Count']:.3f}",
            ],
            [
                "Primary_Count vs. Secondary_Referral_Count",
                f"{correlations.loc['Primary_Count', 'Secondary_Referral_Count']:.3f}",
            ],
            [
                "Pct_Rural vs. Referral_Ratio",
                f"{correlations.loc['Pct_Rural', 'Referral_Ratio']:.3f}",
            ],
        ],
    )
    document.add_paragraph(
        "The strong positive association between total facilities and Primary_Count partly "
        "reflects that sub-centres contribute to total facility counts. The negative association "
        "between rural share and referral ratio is observational; it does not establish a causal "
        "effect or service adequacy."
    )

    document.add_heading("6. Feature engineering and selection", level=1)
    feature_rows = [
        ["Primary_Count", "Sub-centre count", "Represents the selected rural first-contact tier."],
        [
            "Secondary_Referral_Count",
            "CHCs + sub-district hospitals + district hospitals",
            "Summarizes the listed referral-level facility count.",
        ],
        [
            "Pct_Rural",
            "Rural facilities / all facilities x 100",
            "Compares facility mix independent of group size.",
        ],
        [
            "Referral_Ratio",
            "Secondary/referral count / sub-centre count",
            "Compares referral capacity with the selected primary tier.",
        ],
        [
            "SubCen_per_CHC",
            "Sub-centre count / CHC count",
            "Describes the local sub-centre to CHC hierarchy.",
        ],
    ]
    _add_doc_table(document, ["Feature", "Definition", "Reason for use"], feature_rows)
    document.add_paragraph(
        "The source facility codes map to sub-centres, PHCs, CHCs, sub-district hospitals, "
        "and district hospitals. PHCs remain represented in the hierarchy chart and district "
        "summary, while Primary_Count follows the sub-centre definition used for the requested "
        "K=3 benchmark. No population denominator is present, so these indicators do not measure "
        "per-capita coverage."
    )

    document.add_heading("7. Machine learning and evaluation", level=1)
    document.add_paragraph(
        "K-Means is an unsupervised distance-based algorithm. It assigns districts to the nearest "
        "centroid and iteratively updates centroids to reduce within-cluster squared distance. "
        "It is used because the task is exploratory grouping and no ground-truth district labels "
        "are available. StandardScaler is applied so features with larger numeric scales do not "
        "dominate Euclidean distance. The model uses random_state=42 and n_init=10."
    )
    evaluation_rows = [
        [
            int(row["K"]),
            _format_number(row["Inertia"], 2),
            _format_number(row["Silhouette"], 4),
        ]
        for _, row in evaluation.iterrows()
    ]
    _add_doc_table(document, ["K", "Inertia", "Silhouette"], evaluation_rows)
    _add_chart(
        document,
        "kmeans_evaluation.png",
        "Figure 6. K-Means inertia (elbow) and silhouette evaluation for K=2..7.",
    )
    document.add_paragraph(
        "K=2 has the highest tested silhouette (0.6906); K=5 scores 0.4359, K=4 scores "
        "0.4165, and K=3 scores 0.3883. K=3 is retained to match the assignment's requested "
        "three descriptive groups, not because it maximizes silhouette. There is no labeled "
        "truth for accuracy/precision/recall. Silhouette and inertia measure separation and "
        "compactness only; they do not prove that the clusters are clinically meaningful."
    )
    cluster_rows = []
    ordered_labels = [
        "Moderate Rural",
        "Referral-Deficient Rural Districts",
        "Urban Hubs",
    ]
    for label in ordered_labels:
        if label not in profiles.index:
            continue
        row = profiles.loc[label]
        cluster_rows.append(
            [
                label,
                int(row["District_Count"]),
                _format_number(row["Primary_Count"], 1),
                _format_number(row["Secondary_Referral_Count"], 1),
                f"{_format_number(row['Pct_Rural'], 1)}%",
                _format_number(row["Referral_Ratio"], 3),
            ]
        )
    _add_doc_table(
        document,
        [
            "Descriptive cluster",
            "Districts",
            "Mean primary",
            "Mean referral",
            "Mean rural share",
            "Mean referral ratio",
        ],
        cluster_rows,
    )
    _add_chart(
        document,
        "cluster_scatter.png",
        "Figure 7. K=3 district cluster membership. Left: PCA projection of standardized model features; right: rural share versus sub-centre count.",
    )
    document.add_paragraph(
        "Cluster labels are assigned from observed profiles: the lowest-rural-share cluster is "
        "called Urban Hubs; among the remaining groups, the lower referral ratio is called "
        "Referral-Deficient Rural Districts. Actual class counts (491, 188, 22) differ from "
        "the assignment's anticipated (470, 209, 22), while the K=3 silhouette benchmark "
        "(0.3883) matches. The actual values are reported without forcing the anticipated counts."
    )

    document.add_heading("8. Conclusion, limitations, and applications", level=1)
    document.add_paragraph(
        "The retained records are dominated by sub-centres and have a high rural share at the "
        "district level. Counts vary substantially between state-district groups, and the "
        "exploratory K=3 model separates a small lower-rural-share group from two rural-oriented "
        "groups with different relative facility profiles. These findings can help prioritize "
        "data-quality reviews, district-level planning conversations, and follow-up analysis."
    )
    document.add_paragraph(
        "Limitations: source completeness and coordinate quality are not independently validated; "
        "a broad coordinate box does not establish correct administrative placement. Counts are "
        "not adjusted for population, staffing, facility capacity, utilization, service quality, "
        "or patient outcomes. K-Means is sensitive to feature definition, outliers, scaling, and "
        "K; cluster labels are descriptive, not causal or ground-truth. The results describe one "
        "source snapshot and should be checked against current local data before decisions."
    )
    document.add_paragraph(
        "Possible applications include identifying districts for local data validation, comparing "
        "listed primary and referral infrastructure, and prioritizing further investigation. "
        "Any allocation decision should incorporate current population, staffing, capacity, "
        "service-use, and local expert information."
    )

    document.add_heading("Appendix: project files", level=1)
    document.add_paragraph(
        "The reusable analysis is in 03_Source_Code/pipeline.py; the task notebooks are in "
        "02_Jupyter_Notebooks/; the unchanged analysis input is 01_Dataset/raw_dataset.csv; "
        "and generated charts and model outputs are in 04_Visualizations/ and 05_Model_Results/."
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    document.save(REPORT_PATH)


def _set_slide_background(slide, color: tuple[int, int, int] = (248, 250, 253)) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = PptRGBColor(*color)


def _add_slide_title(slide, title: str, subtitle: str | None = None) -> None:
    title_box = slide.shapes.add_textbox(
        PptInches(0.55), PptInches(0.25), PptInches(12.2), PptInches(0.6)
    )
    paragraph = title_box.text_frame.paragraphs[0]
    paragraph.text = title
    paragraph.font.size = PptPt(27)
    paragraph.font.bold = True
    paragraph.font.color.rgb = PptRGBColor(27, 55, 92)
    if subtitle:
        box = slide.shapes.add_textbox(
            PptInches(0.58), PptInches(0.92), PptInches(12), PptInches(0.38)
        )
        p = box.text_frame.paragraphs[0]
        p.text = subtitle
        p.font.size = PptPt(12)
        p.font.color.rgb = PptRGBColor(90, 100, 112)


def _add_bullets(slide, items: list[str], top: float = 1.45, font_size: int = 20) -> None:
    box = slide.shapes.add_textbox(
        PptInches(0.8), PptInches(top), PptInches(11.9), PptInches(5.5)
    )
    frame = box.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.font.size = PptPt(font_size)
        paragraph.space_after = PptPt(12)


def _add_picture(slide, filename: str, left: float, top: float, width: float) -> None:
    path = VISUALIZATION_DIR / filename
    if path.is_file():
        slide.shapes.add_picture(
            str(path), PptInches(left), PptInches(top), width=PptInches(width)
        )


def create_presentation(result: dict[str, object]) -> None:
    raw = result["raw"]
    audit = result["audit"]
    districts = result["districts"]
    evaluation = result["evaluation"]
    profiles = result["cluster_profiles"]

    presentation = Presentation()
    presentation.slide_width = PptInches(13.333)
    presentation.slide_height = PptInches(7.5)
    blank = presentation.slide_layouts[6]

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide, (238, 244, 251))
    title_box = slide.shapes.add_textbox(
        PptInches(0.85), PptInches(1.05), PptInches(11.7), PptInches(1.55)
    )
    title = title_box.text_frame.paragraphs[0]
    title.text = "Geospatial Analysis of Public Health Facilities in India"
    title.font.size = PptPt(33)
    title.font.bold = True
    title.font.color.rgb = PptRGBColor(27, 55, 92)
    for text in [
        "Data Science (M23BCA503) - Assignment 2",
        "Maharaja Institute of Technology Mysore | Department of CSE-AI",
        "Mohammed Ayaan (4MH24CA028)  |  Sudhanva S (4MH24CA053)",
    ]:
        paragraph = title_box.text_frame.add_paragraph()
        paragraph.text = text
        paragraph.font.size = PptPt(19 if text.startswith("Data Science") else 15)
        paragraph.space_after = PptPt(12)
    _add_picture(slide, "india_geospatial_scatter.png", 7.0, 3.4, 4.8)

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "Problem, objectives, and source")
    _add_bullets(
        slide,
        [
            "Problem: describe how listed facilities, rural/urban mix, and referral infrastructure vary by state-district group.",
            "Objectives: clean and validate records; summarize facility distribution; engineer district indicators; visualize patterns; explore district groups.",
            "Dataset: Geocoded Public Health Centres of India; source workbook converted from DOC-20261101-WA0102.xlsx.",
            f"AIKosh catalogue: {SOURCE_URL}",
            "The team confirms the dataset and problem statement were discussed with and verified by faculty.",
        ],
        font_size=17,
    )

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "Data preparation", "Dataset census for the supplied snapshot; not a random sample of all health services.")
    _add_bullets(
        slide,
        [
            f"Input: {len(raw):,} rows and {raw.shape[1]} columns.",
            f"Removed {audit['exact_duplicates_removed']} exact duplicate rows.",
            "Excluded Facility Address (18 non-null values) and Nin_N (34.95% missing).",
            "Parsed coordinates; kept latitude 6-38 N, longitude 68-98 E, and Rural/Urban records.",
            f"Filtered out {audit['rows_removed_by_filters']} additional rows; retained {audit['retained_rows']:,} facilities.",
            f"Aggregated by state + district into {len(districts):,} groups.",
        ],
        font_size=18,
    )

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "Exploratory analysis: where are facilities listed?")
    _add_picture(slide, "top_10_states.png", 0.5, 1.35, 6.2)
    _add_picture(slide, "india_geospatial_scatter.png", 6.75, 1.2, 5.9)
    note = slide.shapes.add_textbox(PptInches(0.7), PptInches(6.65), PptInches(12), PptInches(0.45))
    p = note.text_frame.paragraphs[0]
    p.text = "Uttar Pradesh has the highest retained count (24,048); counts are not population-adjusted coverage."
    p.font.size = PptPt(14)

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "EDA: hierarchy and district variation")
    _add_picture(slide, "facility_hierarchy.png", 0.5, 1.35, 6.1)
    _add_picture(slide, "district_facility_histogram.png", 6.75, 1.35, 6.0)
    _add_bullets(
        slide,
        [
            "Sub-centres are the largest listed facility group.",
            "District facility counts are strongly right-skewed; examine high-count groups as review candidates, not automatically as errors.",
        ],
        top=5.75,
        font_size=14,
    )

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "Features and descriptive statistics")
    _add_bullets(
        slide,
        [
            "Primary_Count = sub-centres; Secondary_Referral_Count = CHCs + sub-district + district hospitals.",
            "Pct_Rural = rural facilities / total facilities; Referral_Ratio = secondary / sub-centres.",
            "SubCen_per_CHC = sub-centres / CHCs; zero-denominator ratios are imputed only for clustering.",
            "Facilities per group: mean 285.05; median 251; maximum 1,164.",
            "Rural share: mean 94.31%; median 98.80%.",
            "Counts are not adjusted for population, staffing, capacity, or utilization.",
        ],
        font_size=18,
    )

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "K-Means: method and evaluation")
    _add_bullets(
        slide,
        [
            "Unsupervised K-Means groups unlabeled districts by distance to cluster centroids.",
            "StandardScaler makes the five numeric features comparable; random_state=42 and n_init=10 support reproducibility.",
            "Inertia shows compactness; silhouette assesses separation. No ground-truth labels exist for accuracy metrics.",
            f"K=3 silhouette = {evaluation.loc[evaluation['K'].eq(3), 'Silhouette'].iloc[0]:.4f}. K=2 is highest among tested K (0.6906).",
            "K=3 is reported for the assignment's requested three descriptive groups, not as the silhouette optimum.",
        ],
        top=1.35,
        font_size=16,
    )
    _add_picture(slide, "kmeans_evaluation.png", 2.5, 4.65, 8.3)

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "K=3 district profiles")
    cluster_lines = []
    for label in ["Moderate Rural", "Referral-Deficient Rural Districts", "Urban Hubs"]:
        if label not in profiles.index:
            continue
        profile = profiles.loc[label]
        cluster_lines.append(
            f"{label}: {int(profile['District_Count'])} districts; "
            f"rural share {profile['Pct_Rural']:.1f}%; "
            f"mean primary {profile['Primary_Count']:.1f}; "
            f"mean referral ratio {profile['Referral_Ratio']:.3f}"
        )
    _add_bullets(slide, cluster_lines, top=1.45, font_size=19)
    note = slide.shapes.add_textbox(PptInches(0.8), PptInches(5.3), PptInches(11.7), PptInches(1.2))
    p = note.text_frame.paragraphs[0]
    p.text = (
        "Computed class counts are 491 / 188 / 22, not the anticipated 470 / 209 / 22. "
        "Report the measured output. Cluster names are relative descriptions, not ground truth."
    )
    p.font.size = PptPt(17)
    p.font.color.rgb = PptRGBColor(130, 55, 30)

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "Where the K=3 clusters appear")
    _add_picture(slide, "cluster_scatter.png", 0.8, 1.3, 11.7)
    note = slide.shapes.add_textbox(
        PptInches(0.9), PptInches(6.65), PptInches(11.5), PptInches(0.45)
    )
    p = note.text_frame.paragraphs[0]
    p.text = (
        "PCA is a 2D visualization of the five standardized features; K-Means was fit in the original five-dimensional space."
    )
    p.font.size = PptPt(12)
    p.font.color.rgb = PptRGBColor(90, 90, 90)

    slide = presentation.slides.add_slide(blank)
    _set_slide_background(slide)
    _add_slide_title(slide, "Conclusion, limitations, and applications")
    _add_bullets(
        slide,
        [
            "The retained records are predominantly rural and dominated by sub-centres; district counts vary widely.",
            "Use the analysis to prioritize data validation and local review of primary/referral facility balance.",
            "Limitations: source completeness and coordinates; no population, staffing, capacity, utilization, or outcomes; clusters depend on features and K.",
            "The geographic scatter is not a boundary-validated map; the cluster labels are exploratory, not causal classifications.",
            "Combine with current population and health-system data before resource decisions.",
        ],
        font_size=18,
    )

    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    presentation.save(PRESENTATION_PATH)

def create_report_pdf() -> None:
    """Render the generated editable report as a paginated PDF."""
    from io import BytesIO

    from docx.oxml.ns import qn
    from docx.table import Table as WordTable
    from docx.text.paragraph import Paragraph
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image as PdfImage,
        Paragraph as PdfParagraph,
        SimpleDocTemplate,
        Spacer,
        Table as PdfTable,
        TableStyle,
    )

    source = Document(REPORT_PATH)
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1B375C"),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportHeading1",
            parent=styles["Heading1"],
            textColor=colors.HexColor("#1B375C"),
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportHeading2",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#2878B5"),
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody", parent=styles["BodyText"], leading=13, spaceAfter=6
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportCaption",
            parent=styles["BodyText"],
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )
    page_width, _ = A4
    content_width = page_width - 1.2 * inch
    story = []

    for element in source.element.body.iterchildren():
        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, source)
            text = paragraph.text.strip()
            if text:
                plain_text = (
                    text.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace("×", "x")
                    .replace("–", "-")
                    .replace("—", "-")
                )
                style_name = paragraph.style.name if paragraph.style else "Normal"
                if style_name == "Title":
                    style = styles["ReportTitle"]
                elif style_name.startswith("Heading 1"):
                    style = styles["ReportHeading1"]
                elif style_name.startswith("Heading 2"):
                    style = styles["ReportHeading2"]
                elif style_name == "Caption":
                    style = styles["ReportCaption"]
                else:
                    style = styles["ReportBody"]
                story.append(PdfParagraph(plain_text, style))
            for image_element in element.xpath(".//a:blip"):
                relationship_id = image_element.get(qn("r:embed"))
                image_bytes = source.part.related_parts[relationship_id].blob
                image = PdfImage(BytesIO(image_bytes))
                scale = min(
                    content_width / image.imageWidth,
                    4.7 * inch / image.imageHeight,
                    1,
                )
                image.drawWidth = image.imageWidth * scale
                image.drawHeight = image.imageHeight * scale
                image.hAlign = "CENTER"
                story.extend([Spacer(1, 4), image, Spacer(1, 6)])
        elif element.tag.endswith("}tbl"):
            word_table = WordTable(element, source)
            rows = [
                [
                    PdfParagraph(
                        cell.text.replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;"),
                        styles["ReportBody"],
                    )
                    for cell in row.cells
                ]
                for row in word_table.rows
            ]
            if rows:
                widths = [content_width / len(rows[0])] * len(rows[0])
                table = PdfTable(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E7F5")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1B375C")),
                            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9AA8B5")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                            ("TOPPADDING", (0, 0), (-1, -1), 3),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                        ]
                    )
                )
                story.extend([table, Spacer(1, 8)])

    def add_page_number(canvas, document) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#66717D"))
        canvas.drawCentredString(page_width / 2, 0.45 * inch, f"Page {document.page}")
        canvas.restoreState()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = SimpleDocTemplate(
        str(REPORT_PDF_PATH),
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.7 * inch,
        title="Data Science Mini Project Report",
        author="MIT Mysore CSE-AI Assignment 2 Team",
    )
    pdf.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)

def main() -> None:
    result = run_pipeline()
    create_report(result)
    create_presentation(result)
    create_report_pdf()
    print(f"Report: {REPORT_PATH}")
    print(f"PDF report: {REPORT_PDF_PATH}")
    print(f"Presentation: {PRESENTATION_PATH}")


if __name__ == "__main__":
    main()
