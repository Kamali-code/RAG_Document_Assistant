from pathlib import Path
import sys

project_folder = Path(__file__).resolve().parent.parent
sys.path.append(str(project_folder))

from src.pdf_reader import read_pdf
from src.text_chunker import split_text

pdf_path = project_folder / "documents" / "sample.pdf"

text = read_pdf(pdf_path)

chunks = split_text(text)

print("TOTAL CHUNKS:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nCHUNK {i + 1}")
    print(chunk)