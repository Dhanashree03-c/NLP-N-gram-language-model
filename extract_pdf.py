import PyPDF2

# Path to your novel PDF
pdf_path = "novel.pdf"
output_path = "sample.txt"

# Open the PDF
with open(pdf_path, "rb") as pdf_file:
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"

# Save to sample.txt
with open(output_path, "w", encoding="utf-8") as f:
    f.write(text.lower())

print(f"Extracted text saved to {output_path}")
