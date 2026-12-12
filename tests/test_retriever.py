from pathlib import Path
import sys

project_folder = Path(__file__).resolve().parent.parent
sys.path.append(str(project_folder))

from fastembed import TextEmbedding

from src.pdf_reader import read_pdf
from src.text_chunker import split_text
from src.embedding_generator import generate_embeddings
from src.vector_database import create_vector_database
from src.retriever import retrieve_documents

pdf_path = project_folder / "documents" / "sample.pdf"

text = read_pdf(pdf_path)

chunks = split_text(text)

model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = generate_embeddings(chunks)

index = create_vector_database(embeddings)

question = "What is the student's CGPA?"

results = retrieve_documents(
    question, model, index, chunks
)

print("USER QUESTION:", question)
print("\nRETRIEVED DOCUMENTS:")

for result in results:
    print(result)