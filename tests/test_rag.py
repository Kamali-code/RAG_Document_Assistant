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
from src.llm import generate_answer

# Step 1: Read PDF
pdf_path = project_folder / "documents" / "sample.pdf"
text = read_pdf(pdf_path)

# Step 2: Split text
chunks = split_text(text)

# Step 3: Generate embeddings
model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = generate_embeddings(chunks)

# Step 4: Create vector database
index = create_vector_database(embeddings)

# Step 5: Ask question
question = "What is the student's CGPA?"

# Step 6: Retrieve relevant document
results = retrieve_documents(
    question, model, index, chunks
)

context = "\n".join(results)

# Step 7: Generate AI answer
answer = generate_answer(question, context)

print("\nUSER QUESTION:")
print(question)

print("\nRETRIEVED CONTEXT:")
print(context)

print("\nAI GENERATED ANSWER:")
print(answer)