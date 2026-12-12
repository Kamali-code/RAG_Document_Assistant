import sys
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent
sys.path.append(str(project_folder))

from src.pdf_reader import read_pdf

file_path = project_folder / "documents" / "sample.pdf"

text = read_pdf(file_path)

print("PDF TEXT EXTRACTION RESULT")
print("--------------------------")
print(text)