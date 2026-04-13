from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.units import cm
from xml.sax.saxutils import escape
import os


def clean_text(text):
    """Escape special characters and ensure safe text for PDF"""
    if not text:
        return ""
    return escape(str(text).strip())


def generate_pdf(mom_sections: dict, pdf_path: str):
    """
    Generate a professional PDF from MoM sections dict
    """

    from pathlib import Path
    Path(pdf_path).parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Heading1"],
        textColor=HexColor("#1F4E79"),
        fontSize=16,
        spaceAfter=14
    )

    heading_style = ParagraphStyle(
        "HeadingStyle",
        parent=styles["Heading2"],
        textColor=HexColor("#2E75B6"),
        fontSize=12,
        spaceAfter=8
    )

    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["Normal"],
        fontSize=9,
        leading=11,
        spaceAfter=6
    )

    story = []

    # -------------------------
    # Title & Metadata
    # -------------------------
    story.append(
        Paragraph(
            clean_text(mom_sections.get("title", "Meeting Minutes")),
            title_style
        )
    )
    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            f"<b>Date:</b> {clean_text(mom_sections.get('date', 'Not mentioned'))}",
            body_style
        )
    )

    participants = mom_sections.get("participants", [])
    participants_text = ", ".join(participants) if participants else "Not mentioned"

    story.append(
        Paragraph(
            f"<b>Participants:</b> {clean_text(participants_text)}",
            body_style
        )
    )
    story.append(Spacer(1, 12))

    # -------------------------
    # Agenda
    # -------------------------
    agenda = mom_sections.get("agenda", [])
    if agenda:
        story.append(Paragraph("Agenda", heading_style))
        for item in agenda:
            story.append(Paragraph(f"• {clean_text(item)}", body_style))
        story.append(Spacer(1, 12))

    # -------------------------
    # Key Discussions
    # -------------------------
    discussion = mom_sections.get("discussion", [])
    if discussion:
        story.append(Paragraph("Key Discussions", heading_style))
        for idx, d in enumerate(discussion, start=1):
            story.append(
                Paragraph(
                    f"{idx}. {clean_text(d[1])}",
                    body_style
                )
            )
        story.append(Spacer(1, 12))

    # -------------------------
    # Decisions
    # -------------------------
    decisions = mom_sections.get("decisions", [])
    if decisions:
        story.append(Paragraph("Decisions Taken", heading_style))
        for idx, d in enumerate(decisions, start=1):
            story.append(
                Paragraph(
                    f"{idx}. {clean_text(d[1])}",
                    body_style
                )
            )
        story.append(Spacer(1, 12))

    # -------------------------
    # Action Items Table
    # -------------------------
    actions = mom_sections.get("actions", [])
    if actions:
        table_data = [
            [Paragraph(h, heading_style) for h in ["Action Item", "Owner", "Deadline"]]
        ]

        for row in actions:
            row_list = list(row) if isinstance(row, (list, tuple)) else [str(row)]
            row_list = row_list + [""] * (3 - len(row_list))  # safety
            table_data.append(
                [Paragraph(clean_text(c), body_style) for c in row_list]
            )

        table = Table(
            table_data,
            colWidths=[7 * cm, 4 * cm, 4 * cm],
            repeatRows=1
        )

        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), HexColor("#D9E1F2")),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor("#1F4E79")),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('ALIGN', (1, 1), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ]))

        story.append(table)
        story.append(Spacer(1, 12))

    # -------------------------
    # Build PDF
    # -------------------------
    doc.build(story)
    print(f"📄 MoM PDF created → {pdf_path}")

    return pdf_path
