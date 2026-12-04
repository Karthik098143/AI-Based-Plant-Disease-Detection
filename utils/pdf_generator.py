"""Professional PDF Diagnostic Report Generator using ReportLab."""

import os
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from models.detection import DetectionHistory
from ml.preprocess import analyze_leaf_visual_pathology
from utils.prevention_engine import build_prevention_plan


PRIMARY_GREEN = colors.HexColor("#14532d")
ACCENT_GREEN = colors.HexColor("#16a34a")
SOFT_GREEN_BG = colors.HexColor("#f0fdf4")
BORDER_GRAY = colors.HexColor("#d1d5db")
WARN_BG = colors.HexColor("#fef3c7")
TEXT_DARK = colors.HexColor("#1f2937")
TEXT_MUTED = colors.HexColor("#4b5563")


def generate_detection_pdf(detection: DetectionHistory, output_path: str) -> str:
    """Create a structured PDF plant health diagnostic report for a detection record."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title=f"Plant Disease Report - {detection.detection_code}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AgroTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.white,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "AgroSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#dcfce7"),
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        leading=15,
        textColor=PRIMARY_GREEN,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyTextAgro",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=TEXT_DARK,
        spaceAfter=4,
    )
    small_muted = ParagraphStyle(
        "SmallMuted",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=TEXT_MUTED,
    )

    elements = []

    # Header Banner
    header_table = Table(
        [
            [
                Paragraph("AI-Based Plant Disease Detection System", title_style),
            ],
            [
                Paragraph(
                    "AgroVision AI Diagnostic Report &amp; Agronomic Recommendations",
                    subtitle_style,
                ),
            ],
        ],
        colWidths=[17.8 * cm],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PRIMARY_GREEN),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, 1), (0, 1), 12),
            ]
        )
    )
    elements.append(header_table)
    elements.append(Spacer(1, 0.4 * cm))

    # Demo / Warning banner if applicable
    if detection.is_demo_prediction:
        demo_box = Table(
            [
                [
                    Paragraph(
                        "<b>DEMO MODE NOTICE:</b> This prediction was generated in simulated demo mode "
                        "because no trained MobileNetV2 weights were installed. Train on PlantVillage for live ML inference.",
                        body_style,
                    )
                ]
            ],
            colWidths=[17.8 * cm],
        )
        demo_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#d97706")),
                    ("PADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        elements.append(demo_box)
        elements.append(Spacer(1, 0.3 * cm))

    # Summary + Image Block
    detected_str = (
        detection.detected_at.strftime("%Y-%m-%d %H:%M UTC")
        if detection.detected_at
        else "N/A"
    )
    user_name = escape(detection.user.full_name) if detection.user else "Registered User"
    meta_rows = [
        ["Detection ID:", escape(detection.detection_code)],
        ["Date & Time:", detected_str],
        ["Submitted By:", user_name],
        ["Detected Plant:", escape(detection.predicted_plant_name)],
        ["Predicted Disease:", escape(detection.predicted_disease_name)],
        ["Confidence Score:", f"{detection.confidence_percent:.2f}%"],
        ["Health Status:", escape(detection.health_status)],
    ]
    meta_table = Table(meta_rows, colWidths=[3.8 * cm, 7.6 * cm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), SOFT_GREEN_BG),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TEXTCOLOR", (0, 0), (-1, -1), TEXT_DARK),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )

    img_cell = Paragraph("Uploaded image unavailable", small_muted)
    if detection.uploaded_image and os.path.exists(detection.uploaded_image.file_path):
        try:
            img_cell = RLImage(
                detection.uploaded_image.file_path,
                width=5.4 * cm,
                height=5.4 * cm,
                kind="proportional",
            )
        except Exception:
            img_cell = Paragraph("Image preview could not be embedded.", small_muted)

    top_grid = Table([[meta_table, img_cell]], colWidths=[11.7 * cm, 6.1 * cm])
    top_grid.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (1, 0), (1, 0), "CENTER"),
                ("BOX", (1, 0), (1, 0), 0.5, BORDER_GRAY),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    elements.append(top_grid)

    if detection.is_low_confidence or detection.is_unsupported:
        elements.append(Spacer(1, 0.3 * cm))
        warn_msg = (
            "<b>Low-Confidence / Unsupported Image Advisory:</b> Model confidence is below the "
            "reliability threshold. Capture a sharp, well-lit image of a single supported leaf and "
            "consult a certified agronomist before taking action."
        )
        warn_tbl = Table([[Paragraph(warn_msg, body_style)]], colWidths=[17.8 * cm])
        warn_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#d97706")),
                    ("PADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        elements.append(warn_tbl)

    disease = detection.disease
    if disease:
        elements.append(Paragraph("Disease Overview &amp; Etiology", section_style))
        if disease.scientific_name:
            elements.append(
                Paragraph(
                    f"<b>Pathogen / Scientific Name:</b> <i>{escape(disease.scientific_name)}</i> "
                    f"({escape(disease.disease_category)} | Severity: {escape(disease.severity_level)})",
                    body_style,
                )
            )
        elements.append(Paragraph(escape(disease.description), body_style))
        elements.append(Paragraph(f"<b>Possible Causes:</b> {escape(disease.causes)}", body_style))

        # Symptoms
        if disease.symptoms:
            elements.append(Paragraph("Observed Symptoms", section_style))
            sym_rows = [["Symptom", "Affected Part", "Description"]]
            for s in disease.symptoms:
                sym_rows.append(
                    [
                        Paragraph(f"<b>{escape(s.symptom_title)}</b>", body_style),
                        Paragraph(escape(s.affected_part), body_style),
                        Paragraph(escape(s.symptom_detail), body_style),
                    ]
                )
            sym_tbl = Table(sym_rows, colWidths=[4.2 * cm, 2.8 * cm, 10.8 * cm])
            sym_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_GREEN),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, 0), 9),
                        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            elements.append(sym_tbl)

        # Prevention
        elements.append(Paragraph("Prevention Methods", section_style))
        elements.append(Paragraph(escape(disease.prevention), body_style))
        elements.append(
            Paragraph(
                f"<b>Recommended Agricultural Practices:</b> {escape(disease.agricultural_practices)}",
                body_style,
            )
        )

        # Treatments
        if disease.treatments:
            elements.append(Paragraph("Recommended Treatment &amp; Management", section_style))
            trt_rows = [["Category", "Action Plan", "Guidance & Precautions"]]
            for t in disease.treatments:
                precaution = f" Note: {t.precaution_note}" if t.precaution_note else ""
                trt_rows.append(
                    [
                        Paragraph(f"<b>{escape(t.treatment_type)}</b>", body_style),
                        Paragraph(f"<b>{escape(t.title)}</b>", body_style),
                        Paragraph(escape(f"{t.description}{precaution}"), body_style),
                    ]
                )
            trt_tbl = Table(trt_rows, colWidths=[3.0 * cm, 4.5 * cm, 10.3 * cm])
            trt_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), ACCENT_GREEN),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, 0), 9),
                        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            elements.append(trt_tbl)

        elements.append(Paragraph("When to Consult an Agricultural Expert", section_style))
        elements.append(Paragraph(escape(disease.expert_consultation_advice), body_style))
    else:
        visual = {}
        if detection.uploaded_image and os.path.exists(detection.uploaded_image.file_path):
            visual = analyze_leaf_visual_pathology(detection.uploaded_image.file_path)
        if visual:
            elements.append(Paragraph("Visual Leaf Pathology Assessment", section_style))
            m = visual.get("metrics", {})
            elements.append(
                Paragraph(
                    f"<b>Measured Surface Breakdown:</b> Healthy Green: {m.get('green_pct', 0)}% | "
                    f"Yellowing/Chlorosis: {m.get('yellow_pct', 0)}% | "
                    f"Brown/Necrotic: {m.get('brown_pct', 0)}% | Pale/Mildew: {m.get('white_pct', 0)}%",
                    body_style,
                )
            )
            elements.append(Paragraph(f"<b>Disease Description:</b> {escape(visual.get('description', ''))}", body_style))
            elements.append(Paragraph("<b>Main Symptoms:</b>", body_style))
            for idx, sym in enumerate(visual.get("symptoms", []), start=1):
                elements.append(Paragraph(f"{idx}. {escape(sym)}", body_style))
            elements.append(Paragraph("<b>Possible Causes:</b>", body_style))
            for cause in visual.get("causes", []):
                elements.append(Paragraph(f"&bull; {escape(cause)}", body_style))
            elements.append(Paragraph(f"<b>Possible Identification:</b> {escape(visual.get('possible_identification', ''))}", body_style))
            elements.append(Paragraph(f"<b>Impact on the Plant:</b> {escape(visual.get('impact', ''))}", body_style))
            elements.append(Paragraph("<b>Recommended Care &amp; Next Steps:</b>", body_style))
            for step in visual.get("care_steps", []):
                elements.append(Paragraph(f"&bull; {escape(step)}", body_style))

    # Tailored 4-Pillar Prevention Plan
    visual_ctx = None
    if not disease and detection.uploaded_image and os.path.exists(detection.uploaded_image.file_path):
        visual_ctx = analyze_leaf_visual_pathology(detection.uploaded_image.file_path)
    prev_plan = build_prevention_plan(disease=disease, visual_analysis=visual_ctx)
    elements.append(Paragraph(f"Actionable Disease Prevention Plan ({escape(prev_plan['category'])})", section_style))
    elements.append(Paragraph(f"<b>Urgency:</b> {escape(prev_plan['urgency'])}", body_style))
    for heading, key in [
        ("Immediate Actions (24-48h)", "immediate"),
        ("Cultural &amp; Field Hygiene", "cultural"),
        ("Water &amp; Soil Nutrition", "nutrition_water"),
        ("Next-Season Prevention", "next_season"),
    ]:
        elements.append(Paragraph(f"<b>{heading}:</b>", body_style))
        for item in prev_plan.get(key, [])[:3]:
            elements.append(Paragraph(f"&bull; {escape(item)}", body_style))

    # Mandatory Academic & Agronomic Disclaimer
    elements.append(Spacer(1, 0.4 * cm))
    disclaimer = (
        "<b>DISCLAIMER:</b> This AI-generated report is intended strictly as a decision-support "
        "screening aid and NOT a guaranteed laboratory diagnosis. Prediction accuracy depends on "
        "image clarity, lighting, crop variety, and model training scope. Never apply chemical "
        "pesticides or fungicides solely on automated output; always verify severe or low-confidence "
        "cases with a qualified agronomist or local agricultural extension office and follow "
        "registered local product labels."
    )
    disc_tbl = Table([[Paragraph(disclaimer, small_muted)]], colWidths=[17.8 * cm])
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f9fafb")),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(disc_tbl)

    doc.build(elements)
    return output_path
