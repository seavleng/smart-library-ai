
from pathlib import Path

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "uploads" / "khmer_test_book.pdf"

FONT_PATH = Path(r"C:\Windows\Fonts\KhmerOSsiemreap.ttf")

if not FONT_PATH.exists():
    raise FileNotFoundError(f"Khmer font not found: {FONT_PATH}")

pdfmetrics.registerFont(
    TTFont(
        "KhmerOS",
        str(FONT_PATH),
        shapable=True,
    )
)

document = SimpleDocTemplate(
    str(OUTPUT_PATH),
    pagesize=A4,
    rightMargin=50,
    leftMargin=50,
    topMargin=50,
    bottomMargin=50,
)

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "KhmerTitle",
    parent=styles["Title"],
    fontName="KhmerOS",
    fontSize=18,
    leading=30,
    alignment=TA_CENTER,
)

body_style = ParagraphStyle(
    "KhmerBody",
    parent=styles["BodyText"],
    fontName="KhmerOS",
    fontSize=12,
    leading=24,
    spaceAfter=14,
)

story = []

# Page 1
story.append(Paragraph(
    "សៀវភៅសាកល្បង៖ បច្ចេកវិទ្យាបញ្ញាសិប្បនិម្មិត",
    title_style,
))
story.append(Spacer(1, 25))

page_one = [
    (
        "បញ្ញាសិប្បនិម្មិត (Artificial Intelligence ឬ AI) "
        "គឺជាបច្ចេកវិទ្យាដែលអាចឱ្យកុំព្យូទ័រអនុវត្តការងារ"
        "ដែលជាធម្មតាត្រូវការបញ្ញារបស់មនុស្ស។"
    ),
    (
        "Machine Learning គឺជាផ្នែកមួយនៃ Artificial Intelligence "
        "ដែលអនុញ្ញាតឱ្យកុំព្យូទ័ររៀនពីទិន្នន័យ និងកែលម្អលទ្ធផល"
        "ដោយមិនចាំបាច់សរសេរកម្មវិធីសម្រាប់គ្រប់ស្ថានភាព។"
    ),
    (
        "Deep Learning គឺជាបច្ចេកទេសមួយនៃ Machine Learning "
        "ដែលប្រើ Neural Networks ដើម្បីស្វែងរកលំនាំស្មុគស្មាញ"
        "ក្នុងទិន្នន័យ។"
    ),
]

for paragraph in page_one:
    story.append(Paragraph(paragraph, body_style))

story.append(PageBreak())

# Page 2
story.append(Paragraph(
    "Retrieval-Augmented Generation (RAG)",
    title_style,
))
story.append(Spacer(1, 25))

page_two = [
    (
        "Retrieval-Augmented Generation (RAG) គឺជាវិធីសាស្ត្រ"
        "ដែលបញ្ចូលការស្វែងរកព័ត៌មានពីឯកសារខាងក្រៅ"
        "ជាមួយការបង្កើតចម្លើយដោយ Large Language Model។"
    ),
    "Embedding គឺជាដំណើរការបម្លែងអត្ថបទទៅជាវ៉ិចទ័រលេខ ដើម្បីឱ្យកុំព្យូទ័រអាចប្រៀបធៀបអត្ថន័យរបស់អត្ថបទបាន។",
    "Vector Database គឺជាប្រព័ន្ធសម្រាប់រក្សាទុក និងស្វែងរក Embeddings ដោយផ្អែកលើភាពស្រដៀងគ្នា។",
    "RAG អាចជួយឱ្យ AI ឆ្លើយសំណួរដោយប្រើព័ត៌មានដែលមាននៅក្នុងឯកសារ និងបង្ហាញប្រភពទំព័រដែលពាក់ព័ន្ធ។",
]

for paragraph in page_two:
    story.append(Paragraph(paragraph, body_style))

document.build(story)

print("========== KHMER PDF CREATED ==========")
print("File:", OUTPUT_PATH)
print("Exists:", OUTPUT_PATH.exists())
print("Size:", OUTPUT_PATH.stat().st_size, "bytes")
