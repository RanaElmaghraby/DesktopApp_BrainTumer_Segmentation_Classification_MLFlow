import json
import sqlite3
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    PageBreak,
    KeepTogether,
)


NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#2878C8")
PALE = colors.HexColor("#EEF3F8")
GREY = colors.HexColor("#65758B")
DARK = colors.HexColor("#26364A")


def _safe(value):
    if value is None or str(value).strip() == "":
        return "-"
    return escape(str(value))


def _yes_no(value):
    return "Yes" if int(value or 0) else "No"


def _resolve_path(root_dir, stored_path):
    """Resolve project-relative and legacy Windows paths robustly."""
    if not stored_path:
        return None

    root = Path(root_dir).resolve()
    raw = str(stored_path).strip().strip('"').replace("\\", "/")
    path = Path(raw)

    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend([
            root / path,
            root / "data" / path,
            root / "data" / "mri_images" / path.name,
            root / "mri_images" / path.name,
            root / "outputs" / path,
        ])

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            if resolved.is_file():
                return resolved
        except (OSError, ValueError):
            continue

    return None


def _load_mask_location(mask_path):
    """Return mask centroid and bounding box in image pixel coordinates."""
    if not mask_path:
        return None
    try:
        with PILImage.open(mask_path) as image:
            mask = np.asarray(image.convert("L")) > 0
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return {"empty": True}
        return {
            "empty": False,
            "centroid_x": float(xs.mean()),
            "centroid_y": float(ys.mean()),
            "x_min": int(xs.min()),
            "y_min": int(ys.min()),
            "x_max": int(xs.max()),
            "y_max": int(ys.max()),
        }
    except Exception:
        return None


def _scaled_image(path, max_width=82 * mm, max_height=66 * mm):
    if not path or not Path(path).is_file():
        return Paragraph("Not available", getSampleStyleSheet()["Italic"])
    with PILImage.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        return Paragraph("Not available", getSampleStyleSheet()["Italic"])
    scale = min(max_width / width, max_height / height)
    return RLImage(str(path), width=width * scale, height=height * scale)


def _section(title, styles):
    return Paragraph(escape(title), styles["SectionCustom"])


def _key_value_table(rows, col_widths, header=None):
    data = []
    if header:
        data.append(header)
    data.extend(rows)
    table = Table(data, colWidths=col_widths, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0EA")),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])
        start = 1
    else:
        start = 0
    for row_index in range(start, len(data)):
        commands.append(("BACKGROUND", (0, row_index), (0, row_index), PALE))
        commands.append(("FONTNAME", (0, row_index), (0, row_index), "Helvetica-Bold"))
    table.setStyle(TableStyle(commands))
    return table


def generate_patient_report(db_path, root_dir, examination_id, output_path):
    """Create a combined PDF report for one saved MRI examination."""
    db_path = Path(db_path)
    root_dir = Path(root_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not db_path.is_file():
        raise FileNotFoundError(f"Patient database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        exam = conn.execute(
            """
            SELECT
                e.id AS examination_id,
                e.patient_id,
                e.image_path,
                e.pixel_width_mm,
                e.pixel_height_mm,
                e.created_at AS examination_date,
                p.full_name,
                p.age,
                p.gender,
                p.phone,
                p.governorate,
                p.city,
                p.diabetes,
                p.hypertension,
                p.heart_disease,
                p.smoking,
                p.created_at AS patient_created_at
            FROM examinations e
            JOIN patients p ON p.id = e.patient_id
            WHERE e.id = ?
            """,
            (int(examination_id),),
        ).fetchone()

        if exam is None:
            raise ValueError(f"Examination {examination_id} was not found.")

        segmentation = conn.execute(
            """
            SELECT * FROM segmentation_results
            WHERE examination_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (int(examination_id),),
        ).fetchone()

        classification = conn.execute(
            """
            SELECT * FROM classification_results
            WHERE examination_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (int(examination_id),),
        ).fetchone()
    finally:
        conn.close()

    original_path = _resolve_path(root_dir, exam["image_path"])
    if original_path is None:
        raise FileNotFoundError("The original MRI image for this examination is missing.")

    mask_path = _resolve_path(root_dir, segmentation["mask_path"]) if segmentation else None
    segmentation_overlay_path = (
        _resolve_path(root_dir, segmentation["overlay_path"]) if segmentation else None
    )
    probability_path = (
        _resolve_path(root_dir, segmentation["probability_path"]) if segmentation else None
    )
    gradcam_heatmap_path = (
        _resolve_path(root_dir, classification["gradcam_heatmap_path"])
        if classification else None
    )
    gradcam_overlay_path = (
        _resolve_path(root_dir, classification["gradcam_overlay_path"])
        if classification else None
    )

    probabilities = {}
    if classification:
        try:
            probabilities = json.loads(classification["probabilities_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            probabilities = {}

    mask_location = _load_mask_location(mask_path)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitleCustom",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=NAVY,
        alignment=TA_CENTER,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="ReportSubtitleCustom",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=GREY,
        alignment=TA_CENTER,
        spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="SectionCustom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="SmallNoteCustom",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=GREY,
    ))
    styles.add(ParagraphStyle(
        name="ImageCaptionCustom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        alignment=TA_CENTER,
        textColor=DARK,
        spaceAfter=4,
    ))

    def draw_page(canvas, document):
        canvas.saveState()
        width, height = A4
        canvas.setStrokeColor(colors.HexColor("#D8E0EA"))
        canvas.setLineWidth(0.5)
        canvas.line(15 * mm, 13 * mm, width - 15 * mm, 13 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(GREY)
        canvas.drawString(15 * mm, 8 * mm, "Brain Tumor AI | AI-assisted analysis report")
        canvas.drawRightString(width - 15 * mm, 8 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=19 * mm,
        title=f"Brain Tumor AI Report - EXAM-{int(examination_id):06d}",
        author="Brain Tumor AI System",
    )

    story = []
    story.append(Paragraph("BRAIN TUMOR AI ANALYSIS REPORT", styles["ReportTitleCustom"]))
    story.append(Paragraph(
        f"Patient ID: PT-{int(exam['patient_id']):06d} &nbsp;&nbsp; | &nbsp;&nbsp; "
        f"Examination ID: EXAM-{int(exam['examination_id']):06d}",
        styles["ReportSubtitleCustom"],
    ))

    story.append(_section("1. Patient Information", styles))
    patient_rows = [
        ["Patient Name", _safe(exam["full_name"]), "Age", _safe(exam["age"])],
        ["Gender", _safe(exam["gender"]), "Phone", _safe(exam["phone"])],
        ["Examination Date", _safe(exam["examination_date"]), "Governorate", _safe(exam["governorate"])],
        ["City / Area", _safe(exam["city"]), "Diabetes", _yes_no(exam["diabetes"])],
        ["Hypertension", _yes_no(exam["hypertension"]), "Heart Disease", _yes_no(exam["heart_disease"])],
        ["Smoking", _yes_no(exam["smoking"]), "", ""],
    ]
    patient_table = Table(patient_rows, colWidths=[31 * mm, 57 * mm, 31 * mm, 61 * mm])
    patient_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0EA")),
        ("BACKGROUND", (0, 0), (0, -1), PALE),
        ("BACKGROUND", (2, 0), (2, -1), PALE),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(patient_table)

    story.append(_section("2. MRI Examination Details", styles))
    with PILImage.open(original_path) as source_image:
        image_width, image_height = source_image.size
    exam_rows = [
        ["Original Image", f"{image_width} x {image_height} pixels"],
        ["Pixel Width", f"{float(exam['pixel_width_mm']):.5f} mm"],
        ["Pixel Height", f"{float(exam['pixel_height_mm']):.5f} mm"],
        ["Source File", _safe(Path(exam["image_path"]).name)],
    ]
    story.append(_key_value_table(exam_rows, [48 * mm, 132 * mm]))

    story.append(_section("3. EfficientNet-B0 Classification", styles))
    if classification:
        class_rows = [
            ["AI-predicted class", _safe(classification["predicted_class"]).upper()],
            ["Top-class softmax score", f"{float(classification['confidence']) * 100:.2f}%"],
            ["ONNX / PyTorch check", "MATCH" if int(classification["onnx_pytorch_agree"]) else "DIFFERENT - review required"],
        ]
        story.append(_key_value_table(class_rows, [58 * mm, 122 * mm]))
        if probabilities:
            score_rows = [["Class", "Softmax score"]]
            for class_name, score in probabilities.items():
                score_rows.append([_safe(class_name), f"{float(score) * 100:.2f}%"])
            story.append(Spacer(1, 4))
            story.append(_key_value_table(score_rows[1:], [90 * mm, 90 * mm], header=score_rows[0]))
    else:
        story.append(Paragraph("EfficientNet classification was not run for this examination.", styles["SmallNoteCustom"]))

    story.append(_section("4. U-Net Segmentation", styles))
    if segmentation:
        seg_rows = [
            ["Predicted mask pixels", f"{int(segmentation['tumor_pixels']):,}"],
            ["Predicted 2D segmented area", f"{float(segmentation['tumor_area_mm2']):,.2f} mm2"],
            ["Mask coverage", f"{float(segmentation['mask_percentage']):.2f}%"],
            ["Segmentation threshold", "0.50"],
        ]
        story.append(_key_value_table(seg_rows, [58 * mm, 122 * mm]))
        if mask_location and not mask_location.get("empty"):
            location_text = (
                f"Centroid: x={mask_location['centroid_x']:.1f}, "
                f"y={mask_location['centroid_y']:.1f} pixels; "
                f"bounding box: x={mask_location['x_min']} to {mask_location['x_max']}, "
                f"y={mask_location['y_min']} to {mask_location['y_max']} pixels."
            )
        elif mask_location and mask_location.get("empty"):
            location_text = "The predicted mask contains no positive pixels."
        else:
            location_text = "Segmentation image coordinates are unavailable."
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "<b>Mask location (image coordinates only):</b> " + escape(location_text),
            styles["SmallNoteCustom"],
        ))
    else:
        story.append(Paragraph("U-Net segmentation was not run for this examination.", styles["SmallNoteCustom"]))

    story.append(Spacer(1, 8))
    story.append(PageBreak())
    story.append(Paragraph("IMAGE FINDINGS", styles["ReportTitleCustom"]))
    story.append(Paragraph(
        f"EXAM-{int(exam['examination_id']):06d} | PT-{int(exam['patient_id']):06d}",
        styles["ReportSubtitleCustom"],
    ))

    image_items = [
        ("Original MRI", original_path),
        ("U-Net Segmentation Overlay", segmentation_overlay_path),
        ("Predicted Tumor Mask", mask_path),
        ("U-Net Probability Map", probability_path),
        ("EfficientNet Grad-CAM Heatmap", gradcam_heatmap_path),
        ("EfficientNet Grad-CAM Overlay", gradcam_overlay_path),
    ]

    image_rows = []
    for index in range(0, len(image_items), 2):
        row = []
        for title, path in image_items[index:index + 2]:
            cell = [
                Paragraph(escape(title), styles["ImageCaptionCustom"]),
                _scaled_image(path),
            ]
            row.append(cell)
        if len(row) == 1:
            row.append(Paragraph("", styles["Normal"]))
        image_rows.append(row)

    image_table = Table(
        image_rows,
        colWidths=[90 * mm, 90 * mm],
        rowHeights=None,
        hAlign="CENTER",
    )
    image_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#D8E0EA")),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D8E0EA")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(image_table)

    story.append(Spacer(1, 12))

    doc.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    return output_path
