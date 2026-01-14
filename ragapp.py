import weaviate
import ollama
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -----------------------------
# CONFIG
# -----------------------------
WEAVIATE_URL = "http://localhost:8080"
CLASS_NAME = "PDFDocument"
PDF_PATH = "./files/bank_financials.pdf"   # <-- put your PDF here
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3"


# -----------------------------
# WEAVIATE CLIENT
# -----------------------------
client = weaviate.Client(WEAVIATE_URL)


# -----------------------------
# CREATE SCHEMA (if not exists)
# -----------------------------
if not client.schema.exists(CLASS_NAME):
    client.schema.create_class({
        "class": CLASS_NAME,
        "vectorizer": "none",
        "properties": [
            {"name": "text", "dataType": ["text"]},
            {"name": "source", "dataType": ["text"]}
        ]
    })


# -----------------------------
# LOAD & CHUNK PDF
# -----------------------------
def load_pdf(path: str) -> list[str]:
    reader = PdfReader(path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() or ""
    return full_text


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

pdf_text = load_pdf(PDF_PATH)
chunks = text_splitter.split_text(pdf_text)


# -----------------------------
# EMBEDDINGS (OLLAMA)
# -----------------------------
def embed_text(text: str):
    return ollama.embeddings(
        model=EMBED_MODEL,
        prompt=text
    )["embedding"]


# -----------------------------
# INGEST INTO WEAVIATE
# -----------------------------
print("Indexing PDF into Weaviate...")

for chunk in chunks:
    vector = embed_text(chunk)

    client.data_object.create(
        data_object={
            "text": chunk,
            "source": PDF_PATH
        },
        class_name=CLASS_NAME,
        vector=vector
    )

print("PDF successfully indexed.\n")


# -----------------------------
# SEARCH WEAVIATE
# -----------------------------
def search_weaviate(query: str, limit=3):
    query_vector = embed_text(query)

    result = (
        client.query
        .get(CLASS_NAME, ["text"])
        .with_near_vector({"vector": query_vector})
        .with_limit(limit)
        .do()
    )

    return [
        item["text"]
        for item in result["data"]["Get"][CLASS_NAME]
    ]


# -----------------------------
# GENERATE ANSWER (OLLAMA)
# -----------------------------
def generate_answer(context_chunks, question):
    context = "\n\n".join(context_chunks)

    prompt = f"""
        Use the following context to answer the question.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """

    response = ollama.generate(
        model=LLM_MODEL,
        prompt=prompt
    )

    return response["response"]


# -----------------------------
# USER QUERY LOOP
# -----------------------------
while True:
    user_query = input("\nAsk a question (or type 'exit'): ")

    if user_query.lower() == "exit":
        break

    retrieved_chunks = search_weaviate(user_query)
    answer = generate_answer(retrieved_chunks, user_query)

    print("\nAnswer:\n", answer)