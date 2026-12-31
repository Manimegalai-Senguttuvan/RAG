import io
from pypdf import PdfReader
from langchain_core.documents import Document


def extract_pdf_documents(uploaded_file):

    # Read the uploaded PDF as bytes
    pdf_bytes = uploaded_file.getvalue()

    # Create a PDF reader
    pdf_reader = PdfReader(io.BytesIO(pdf_bytes))

    documents = []

    # Extract text from each page
    for page_number, page in enumerate(pdf_reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            document = Document(
                page_content=text,
                metadata={
                    "page": page_number,
                    "source": uploaded_file.name
                }
            )

            documents.append(document)

    # Check whether the PDF contains readable text
    if not documents:
        raise ValueError(
            "No readable text found in the PDF. "
            "The PDF may be scanned or image-based."
        )

    return documents