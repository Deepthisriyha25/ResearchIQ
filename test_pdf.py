
from utils.pdf_processor import extract_pages_from_pdf
from utils.text_splitter import split_documents
from utils.vector_store import create_vector_store
from utils.qa_engine import ask_question

with open("data/sample.pdf", "rb") as file:
    pdf_bytes = file.read()

pages = extract_pages_from_pdf(pdf_bytes)
chunks = split_documents(pages)

vector_store = create_vector_store(chunks)

question = "How do advanced English learners use mobile devices for language learning?"

result = ask_question(vector_store, question)

print("\nQuestion:", question)

print("\nAI Answer:")
print(result["answer"])

print("\nSources:")

for source in result["sources"]:
    print("File:", source["source"])
    print("Page:", source["page_number"])
