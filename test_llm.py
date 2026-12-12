
from src.llm import generate_answer

question = "What is the student's CGPA?"

context = """
STUDENT INFORMATION

Name: Kamali
Department: Information Technology
College: Agni College of Technology
Year: Final Year
CGPA: 8.6

COURSE DETAILS
Subject: Data Analytics
Topics: Excel, SQL, Python, Power BI
"""

print("Testing RAG answer generation...")

try:
    answer = generate_answer(question, context)

    print("\nQUESTION:")
    print(question)

    print("\nGENERATED ANSWER:")
    print(answer)

except Exception as e:
    print("\nERROR:")
    print(e)
