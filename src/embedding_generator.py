from fastembed import TextEmbedding

model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def generate_embeddings(chunks):

    embeddings = list(model.embed(chunks))

    return embeddings