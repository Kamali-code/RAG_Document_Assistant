from pathlib import Path
import sys

project_folder = Path(__file__).resolve().parent.parent
sys.path.append(str(project_folder))

from src.pdf_reader import read_pdf
from src.text_chunker import split_text
from src.embedding_generator import generate_embeddings
from src.vector_database import create_vector_database

pdf_path = project_folder / "documents" / "sample.pdf"

text = read_pdf(pdf_path)

chunks = split_text(text)

embeddings = generate_embeddings(chunks)

index = create_vector_database(embeddings)

print("VECTOR DATABASE CREATED SUCCESSFULLY")
print("TOTAL VECTORS:", index.ntotal)
print("VECTOR DIMENSIONS:", index.d)