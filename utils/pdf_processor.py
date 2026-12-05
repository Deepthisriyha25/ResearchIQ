
import pymupdf


def extract_pages_from_pdf(pdf_bytes):
    extracted_pages = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            if text.strip():
                extracted_pages.append({
                    "page_number": page_number,
                    "text": text
                })

    return extracted_pages
