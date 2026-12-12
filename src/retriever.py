
import numpy as np


def retrieve_documents(question, model, index, chunks, top_k=3):
    question_embedding = list(model.embed([question]))
    query_vector = np.array(question_embedding).astype("float32")

    k = min(top_k, index.ntotal)
    distances, indices = index.search(query_vector, k)

    results = []

    for i in indices[0]:
        if i != -1:
            results.append(chunks[i])

    return results


def retrieve_documents_with_sources(
    question, model, index, chunks, chunk_sources, top_k=3
):
    question_embedding = list(model.embed([question]))
    query_vector = np.array(question_embedding).astype("float32")

    k = min(top_k, index.ntotal)
    distances, indices = index.search(query_vector, k)

    results = []

    for i in indices[0]:
        if i != -1:
            results.append({
                "text": chunks[i],
                "source": chunk_sources[i]
            })

    return results
