from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUT_DIR / "charts"
REPORT_DIR = BASE_DIR / "report"
REPORT_PATH = REPORT_DIR / "Titanic_Survival_Analysis_Report.pdf"

NAVY = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
ACCENT_BLUE = colors.HexColor("#0072B2")
ACCENT_ORANGE = colors.HexColor("#D55E00")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
WHITE = colors.white

REQUIRED_CHARTS = [
    "01_missingness_and_overall_survival.png",
    "02_survival_by_sex_and_pclass.png",
    "03_survival_by_age_and_fare.png",
    "04_survival_by_title_and_family.png",
    "05_survival_by_cabin_and_embarked.png",
    "06_fare_quartile_and_agegroup_survival.png",
]


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total_pages)
            super().showPage()
        super().save()

    def _draw_footer(self, total_pages: int) -> None:
        self.saveState()
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.6)
        self.line(16 * mm, 13 * mm, A4[0] - 16 * mm, 13 * mm)
        self.setFont("Helvetica", 8)
        self.setFillColor(MUTED)
        self.drawString(
            16 * mm,
            8.8 * mm,
            "Snehasish Das | BeeSkilled Data Science with Python (Week 4 Capstone) | Reg. No. 17-01-45-0071154",
        )
        self.drawRightString(
            A4[0] - 16 * mm,
            8.8 * mm,
            f"Page {self._pageNumber} of {total_pages}",
        )
        self.restoreState()


def validate_inputs() -> Path:
    missing = [str(CHARTS_DIR / name) for name in REQUIRED_CHARTS if not (CHARTS_DIR / name).exists()]
    tests_csv = OUTPUT_DIR / "hypothesis_tests_summary.csv"
    if not tests_csv.exists():
        missing.append(str(tests_csv))
    if missing:
        missing_str = "\n  - ".join(missing)
        raise FileNotFoundError(
            f"Required analysis outputs are missing. Run titanic_survival_analysis.py first:\n  - {missing_str}"
        )
    return tests_csv


def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "banner_title": ParagraphStyle(
            "BannerTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=17.5,
            leading=21.5,
            textColor=WHITE,
            alignment=TA_LEFT,
            spaceAfter=3,
        ),
        "banner_sub": ParagraphStyle(
            "BannerSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#E2E8F0"),
            alignment=TA_LEFT,
        ),
        "section": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=5,
        ),
        "subsection": ParagraphStyle(
            "SubHeading",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.2,
            leading=13.5,
            textColor=SLATE,
            spaceBefore=7,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "BodyTextCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.2,
            textColor=SLATE,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=12.8,
            leftIndent=12,
            firstLineIndent=-8,
            textColor=SLATE,
            spaceAfter=3.5,
        ),
        "caption": ParagraphStyle(
            "ChartCaption",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=12.0,
            textColor=SLATE,
            spaceBefore=3,
            spaceAfter=8,
        ),
        "kpi_val": ParagraphStyle(
            "KpiVal",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=17,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "kpi_lbl": ParagraphStyle(
            "KpiLbl",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.5,
            textColor=MUTED,
            alignment=TA_CENTER,
        ),
        "table_hdr": ParagraphStyle(
            "TableHdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=10.5,
            textColor=WHITE,
            alignment=TA_LEFT,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=10.8,
            textColor=SLATE,
            alignment=TA_LEFT,
        ),
        "table_num": ParagraphStyle(
            "TableNum",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=10.8,
            textColor=SLATE,
            alignment=TA_RIGHT,
        ),
    }


def scaled_image(img_path: Path, max_width: float, max_height: float) -> Image:
    iw, ih = ImageReader(str(img_path)).getSize()
    scale = min(max_width / iw, max_height / ih)
    img = Image(str(img_path), width=iw * scale, height=ih * scale)
    img.hAlign = "CENTER"
    return img


def make_styled_table(data: list[list], col_widths: list[float], right_align_cols: set[int] | None = None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    if right_align_cols:
        for col_idx in right_align_cols:
            style_cmds.append(("ALIGN", (col_idx, 1), (col_idx, -1), "RIGHT"))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def build_report() -> None:
    tests_csv = validate_inputs()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tests_df = pd.read_csv(tests_csv, dtype={"P_Value_Formatted": str})

    styles = build_styles()
    usable_width = A4[0] - 32 * mm

    doc = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=18 * mm,
        title="Titanic Survival Analysis — Executive Report",
        author="Snehasish Das",
    )

    story = []

    # Page 1: Title Banner, KPI Strip, Executive Summary, Dataset & Missingness Audit
    banner_table = Table(
        [
            [
                Paragraph("Titanic Passenger Survival Analysis", styles["banner_title"]),
            ],
            [
                Paragraph(
                    "Week 4 Final Data Analysis Report | BeeSkilled — Data Science with Python (25/12/2026 - 05/02/2027)<br/>"
                    "<b>Author:</b> Snehasish Das (B.Tech CSE — AI &amp; ML, Final Year, Ghani Khan Choudhury Institute of Engineering and Technology, Malda) | "
                    "<b>Reg. No.:</b> 17-01-45-0071154",
                    styles["banner_sub"],
                ),
            ],
        ],
        colWidths=[usable_width],
    )
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (0, 0), 10),
                ("BOTTOMPADDING", (0, 1), (0, 1), 10),
                ("TOPPADDING", (0, 1), (0, 1), 2),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 8))

    kpi_width = usable_width / 4.0
    kpi_cards = Table(
        [
            [
                Paragraph("891", styles["kpi_val"]),
                Paragraph("38.38%", styles["kpi_val"]),
                Paragraph("74.20% vs 18.89%", styles["kpi_val"]),
                Paragraph("62.96% vs 24.24%", styles["kpi_val"]),
            ],
            [
                Paragraph("Passengers Audited<br/>(12 columns, 0 duplicates)", styles["kpi_lbl"]),
                Paragraph("Overall Survival Rate<br/>(342 survived / 549 died)", styles["kpi_lbl"]),
                Paragraph("Female vs Male Survival<br/>(233/314 vs 109/577)", styles["kpi_lbl"]),
                Paragraph("1st vs 3rd Class Survival<br/>(136/216 vs 119/491)", styles["kpi_lbl"]),
            ],
        ],
        colWidths=[kpi_width] * 4,
    )
    kpi_cards.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                ("VALIGN", (0, 1), (-1, 1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
            ]
        )
    )
    story.append(kpi_cards)
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. Executive Summary", styles["section"]))
    story.append(
        Paragraph(
            "Analysis of all 891 records in <b>Titanic-Dataset.csv</b> shows that passenger survival (38.38% overall) was "
            "sharply stratified by demographic and socioeconomic attributes. Sex and social title exhibited the strongest "
            "statistical associations with survival: 74.20% of female passengers survived compared to 18.89% of male passengers "
            "(chi-square = 260.72, p = 1.197e-58), and title groups ranged from 79.37% for <b>Mrs</b> (100/126) and 70.27% for "
            "<b>Miss</b> (130/185) down to 15.67% for <b>Mr</b> (81/517; chi-square = 288.12, p = 3.958e-61).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Passenger class compounded this divide: 1st-class women survived at 96.81% (91/94) and 2nd-class women at 92.11% "
            "(70/76), whereas 3rd-class women survived at 50.00% (72/144) and 3rd-class men at 13.54% (47/347). Survival also "
            "rose monotonically with fare quartile (19.73% in Q1 to 58.11% in Q4; Mann-Whitney U = 129,951.5, p = 4.553e-22) "
            "and peaked for small families of 2 to 4 members (55.28% to 72.41%). Overall continuous age was not statistically "
            "significant (U = 57,682.0, p = 0.1605 on n = 714) because survival advantages were concentrated in children aged "
            "0-12 (57.97%) while seniors aged 61-80 recorded 22.73% survival.",
            styles["body"],
        )
    )

    story.append(Paragraph("2. Dataset Profile, Missingness Audit, and Methodology", styles["section"]))
    story.append(
        Paragraph(
            "The source file contains 891 passenger records across 12 variables with zero exact duplicates. Three columns "
            "contain missing values, and 15 records have <b>Fare = 0.0</b> (retained as valid historical records rather than "
            "discarded). Missingness was handled conservatively so analytical distributions and hypothesis tests reflect "
            "observed data without imputation distortion:",
            styles["body"],
        )
    )

    audit_data = [
        [
            Paragraph("Column", styles["table_hdr"]),
            Paragraph("Missing", styles["table_hdr"]),
            Paragraph("Audit Finding &amp; Analytical Handling", styles["table_hdr"]),
        ],
        [
            Paragraph("<b>Cabin</b>", styles["table_cell"]),
            Paragraph("687 (77.10%)", styles["table_cell"]),
            Paragraph(
                "Strings were not imputed. Engineered <b>HasCabin</b> (1 if recorded, 0 if missing) and <b>Deck</b> "
                "(initial cabin letter or 'Unknown').",
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("<b>Age</b>", styles["table_cell"]),
            Paragraph("177 (19.87%)", styles["table_cell"]),
            Paragraph(
                "Missingness is strongly skewed toward 3rd class: 3rd female 29.2% (42/144) and 3rd male 27.1% (94/347) "
                "vs. 1st male 17.2% (21/122), 1st female 9.6% (9/94), 2nd male 8.3% (9/108), and 2nd female 2.6% (2/76). "
                "Age histograms, bins, and Mann-Whitney U tests use non-null Age (n=714). <b>Age_Imputed</b> uses (Pclass, Sex) "
                "medians for table completeness instead of the global median (28.0), which biases 3rd-class ages upward.",
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("<b>Embarked</b>", styles["table_cell"]),
            Paragraph("2 (0.22%)", styles["table_cell"]),
            Paragraph(
                "PassengerId 62 (Icard, Miss. Amelie) and PassengerId 830 (Stone, Mrs. George Nelson): both 1st-class female "
                "survivors sharing Ticket 113572, Cabin B28, and Fare 80.0. Mode-filled ('S') in <b>Embarked_Clean</b>; "
                "Chi-square test runs on non-null records (n=889).",
                styles["table_cell"],
            ),
        ],
        [
            Paragraph("<b>Fare = 0.0</b>", styles["table_cell"]),
            Paragraph("0 (15 zeros)", styles["table_cell"]),
            Paragraph(
                "All 15 zero-fare rows were preserved and audited. Boxplots apply <b>log1p(Fare)</b> to accommodate extreme "
                "right skew (max 512.33) while retaining zero values cleanly at 0.0.",
                styles["table_cell"],
            ),
        ],
    ]
    story.append(make_styled_table(audit_data, [24 * mm, 24 * mm, usable_width - 48 * mm]))

    # Page 2: Visual Findings Part 1 (Charts 01 and 02)
    story.append(PageBreak())
    story.append(Paragraph("3. Key Survival Drivers and Visual Findings", styles["section"]))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))

    story.append(
        KeepTogether(
            [
                Paragraph("3.1 Missingness Profile and Baseline Survival Rate", styles["subsection"]),
                scaled_image(CHARTS_DIR / "01_missingness_and_overall_survival.png", usable_width, 67 * mm),
                Paragraph(
                    "<b>Key Takeaway:</b> Only 38.38% (342/891) of passengers survived. Missingness is heavily concentrated in "
                    "Cabin (77.10%) and Age (19.87%), making cabin record presence itself an informative socioeconomic signal "
                    "and requiring non-null Age evaluation (n=714) for unbiased age analysis.",
                    styles["caption"],
                ),
            ]
        )
    )

    story.append(Spacer(1, 6))

    story.append(
        KeepTogether(
            [
                Paragraph("3.2 Sex, Passenger Class, and Their Combined Interaction", styles["subsection"]),
                scaled_image(CHARTS_DIR / "02_survival_by_sex_and_pclass.png", usable_width, 69 * mm),
                Paragraph(
                    "<b>Key Takeaway:</b> Sex and Pclass interact strongly. Female survival exceeded male survival in every "
                    "ticket class (1st: 96.81% vs 36.89%; 2nd: 92.11% vs 15.74%; 3rd: 50.00% vs 13.54%). Notably, 3rd-class "
                    "females (50.00%) still survived at a higher rate than 1st-class males (36.89%), while 3rd-class males "
                    "accounted for 300 of the 549 total fatalities.",
                    styles["caption"],
                ),
            ]
        )
    )

    # Page 3: Visual Findings Part 2 (Charts 03 and 04)
    story.append(PageBreak())
    story.append(Paragraph("3. Key Survival Drivers and Visual Findings (Continued)", styles["section"]))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))

    story.append(
        KeepTogether(
            [
                Paragraph("3.3 Continuous Age Distribution and Fare Stratification", styles["subsection"]),
                scaled_image(CHARTS_DIR / "03_survival_by_age_and_fare.png", usable_width, 69 * mm),
                Paragraph(
                    "<b>Key Takeaway:</b> Observed Age distributions (n=714) overlap heavily across adult ranges (survived mean "
                    "28.34, median 28.00 vs. non-survived mean 30.63, median 28.00), with a visible survivor surplus among young "
                    "children. By contrast, survivors paid substantially higher fares (mean 48.40, median 26.00 vs. 22.12, median "
                    "10.50), reflecting mean class fares of 84.15 (1st), 20.66 (2nd), and 13.68 (3rd).",
                    styles["caption"],
                ),
            ]
        )
    )

    story.append(Spacer(1, 6))

    story.append(
        KeepTogether(
            [
                Paragraph("3.4 Extracted Social Titles and Family Size Dynamics", styles["subsection"]),
                scaled_image(CHARTS_DIR / "04_survival_by_title_and_family.png", usable_width, 69 * mm),
                Paragraph(
                    "<b>Key Takeaway:</b> Extracting social titles captures both sex and age-status: <b>Mrs</b> (79.37%) and "
                    "<b>Miss</b> (70.27%) led survival, while boys titled <b>Master</b> survived at 57.50% (23/40) compared to "
                    "15.67% for adult men titled <b>Mr</b> (81/517). Family size followed an inverted-U curve: small groups of "
                    "2-4 members survived at 55.28%-72.41%, whereas solo passengers survived at 30.35% (163/537) and families of "
                    "8 (0/6) or 11 (0/7) recorded 0.00% survival.",
                    styles["caption"],
                ),
            ]
        )
    )

    # Page 4: Visual Findings Part 3 (Charts 05 and 06)
    story.append(PageBreak())
    story.append(Paragraph("3. Key Survival Drivers and Visual Findings (Continued)", styles["section"]))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))

    story.append(
        KeepTogether(
            [
                Paragraph("3.5 Cabin Record Availability and Embarkation Port", styles["subsection"]),
                scaled_image(CHARTS_DIR / "05_survival_by_cabin_and_embarked.png", usable_width, 69 * mm),
                Paragraph(
                    "<b>Key Takeaway:</b> Passengers with a recorded cabin survived at 66.67% (136/204) vs. 29.99% (206/687) "
                    "for those without a recorded cabin, reflecting the concentration of cabin records in 1st class. Across "
                    "known embarkation ports (n=889), Cherbourg (C) recorded 55.36% survival (93/168) vs. 38.96% for Queenstown "
                    "(30/77) and 33.70% for Southampton (217/644), driven largely by Cherbourg's 50.6% 1st-class passenger share.",
                    styles["caption"],
                ),
            ]
        )
    )

    story.append(Spacer(1, 6))

    story.append(
        KeepTogether(
            [
                Paragraph("3.6 Fare Quartiles and Non-Linear Age Group Survival", styles["subsection"]),
                scaled_image(CHARTS_DIR / "06_fare_quartile_and_agegroup_survival.png", usable_width, 69 * mm),
                Paragraph(
                    "<b>Key Takeaway:</b> Survival climbed steadily across fare quartiles from 19.73% in Q1 (&lt;=7.91) to "
                    "30.36% in Q2, 45.50% in Q3, and 58.11% in Q4 (&gt;31.00). Age-group binning (n=714) exposes why the global "
                    "rank test on continuous Age was non-significant: young adults (38.27%) and adults (40.00%) tracked the "
                    "overall baseline, while children 0-12 survived at 57.97% (40/69) and seniors 61-80 at 22.73% (5/22).",
                    styles["caption"],
                ),
            ]
        )
    )

    # Page 5: Statistical Hypothesis Tests, Data Limitations & Confounding Notes, Conclusion
    story.append(PageBreak())
    story.append(Paragraph("4. Statistical Hypothesis Testing Summary (alpha = 0.05)", styles["section"]))
    story.append(
        Paragraph(
            "Six categorical features were tested against <b>Survived</b> using Pearson Chi-square tests of independence, "
            "and two continuous variables were evaluated using two-sided Mann-Whitney U tests to handle right-skewed "
            "and non-normal distributions:",
            styles["body"],
        )
    )

    stat_rows = [
        [
            Paragraph("Feature", styles["table_hdr"]),
            Paragraph("Test", styles["table_hdr"]),
            Paragraph("n", styles["table_hdr"]),
            Paragraph("Statistic", styles["table_hdr"]),
            Paragraph("DOF", styles["table_hdr"]),
            Paragraph("p-value", styles["table_hdr"]),
            Paragraph("Result", styles["table_hdr"]),
        ]
    ]
    for row in tests_df.itertuples():
        stat_display = f"{row.Statistic:,.1f}" if row.Test == "Mann-Whitney U" else f"{row.Statistic:.2f}"
        result_txt = (
            "<font color='#0072B2'><b>Significant</b></font>"
            if row.Significant_at_0_05 == "Yes"
            else "<font color='#D55E00'><b>Not Significant</b></font>"
        )
        stat_rows.append(
            [
                Paragraph(f"<b>{row.Feature}</b>", styles["table_cell"]),
                Paragraph(str(row.Test), styles["table_cell"]),
                Paragraph(str(row.Sample_Size), styles["table_num"]),
                Paragraph(stat_display, styles["table_num"]),
                Paragraph(str(row.DOF), styles["table_num"]),
                Paragraph(f"{row.P_Value:.3e}" if row.P_Value < 0.001 else f"{row.P_Value:.4f}", styles["table_num"]),
                Paragraph(result_txt, styles["table_cell"]),
            ]
        )

    story.append(
        make_styled_table(
            stat_rows,
            [28 * mm, 33 * mm, 15 * mm, 25 * mm, 13 * mm, 27 * mm, usable_width - 141 * mm],
            right_align_cols={2, 3, 4, 5},
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("5. Data Limitations and Confounding Notes", styles["section"]))
    limitations = [
        "<b>Missing-At-Random (MAR) Age Skew:</b> Missing Age records (177/891) are disproportionately concentrated in "
        "3rd-class passengers (29.2% of 3rd-class females and 27.1% of 3rd-class males vs. 2.6% of 2nd-class females). "
        "Evaluating non-null Age (n=714) avoids artificial density spikes from imputation, though 3rd-class adults are "
        "slightly under-represented in observed age statistics.",
        "<b>Socioeconomic Confounding Across Fare, Pclass, HasCabin, and Embarked:</b> These four features are strongly "
        "inter-correlated proxies for ticket tier and deck proximity to lifeboats. Cherbourg's elevated survival rate "
        "(55.36%) primarily reflects its 50.6% 1st-class passenger mix rather than an independent port effect.",
        "<b>Ticket-Level Fare Pooling:</b> Group and family tickets share a combined Fare value across multiple rows "
        "(681 unique tickets across 891 passengers), inflating raw per-row fare for some traveling parties.",
        "<b>Observational Scope (Correlation vs. Causation):</b> This dataset represents an observational subset of "
        "passengers without crew records or physical cabin coordinates. All statistical findings measure association "
        "with survival outcomes rather than direct causal proof.",
    ]
    for item in limitations:
        story.append(Paragraph(f"- {item}", styles["bullet"]))

    story.append(Spacer(1, 6))
    story.append(Paragraph("6. Conclusion", styles["section"]))
    story.append(
        Paragraph(
            "Passenger survival aboard the Titanic followed a clear demographic and socioeconomic hierarchy. Sex and "
            "extracted social title were the strongest individual discriminators of survival, closely reinforced by "
            "passenger class, fare level, and recorded cabin status. Small family groups of 2 to 4 members and children "
            "aged 0 to 12 experienced materially higher survival rates than solo adult males, seniors, and very large "
            "third-class families. Together, the missingness audit, engineered features, six multi-panel visualizations, "
            "and formal non-parametric and Chi-square hypothesis tests provide a reproducible, quantitative view of "
            "survival patterns across all 891 passenger records.",
            styles["body"],
        )
    )

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Executive PDF report generated: {REPORT_PATH}")


if __name__ == "__main__":
    build_report()
