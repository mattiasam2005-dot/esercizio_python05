import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from chromadb.utils import embedding_functions


# ============================================================
# 1. CARICAMENTO API KEY
# ============================================================

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")

if not openai_key:
    raise ValueError(
        "API key non trovata. Controlla di aver creato il file .env "
        "e di aver inserito OPENAI_API_KEY."
    )


# ============================================================
# 2. LETTURA DEI DOCUMENTI
# ============================================================

documents_dir = "resumes"

documents = []
metadatas = []
ids = []

id = 0

for filename in os.listdir(documents_dir):

    if filename.endswith(".txt"):

        file_path = os.path.join(documents_dir, filename)

        with open(file_path, "r", encoding="utf-8") as file:

            chunks = file.read().replace("\n", ".").split("###")

            for chunk in chunks:

                if not chunk.isspace() and chunk != "":

                    documents.append(chunk)

                    metadatas.append({
                        "source": filename,
                        "info": chunks[1]
                    })

                    ids.append(str(id))

                    id += 1


# ============================================================
# 3. CREAZIONE EMBEDDING FUNCTION
# ============================================================

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_key,
    model_name="text-embedding-3-small"
)


# ============================================================
# 4. CREAZIONE VECTOR DATABASE
# ============================================================

chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(
    name="CVs",
    embedding_function=openai_ef
)


# ============================================================
# 5. INSERIMENTO DEI DOCUMENTI NEL VECTOR DATABASE
# ============================================================

collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)


# ============================================================
# 6. DOMANDA DELL'UTENTE
# ============================================================

user_question = "mi serve qualcuno per promuovere il mio prodotto"


# ============================================================
# 7. RICERCA SEMANTICA
# ============================================================

results = collection.query(
    query_texts=[user_question],
    n_results=1
)


# ============================================================
# 8. CREAZIONE DEL CONTEXT
# ============================================================

context = f"""
CONTESTO:

Nome file:
{results['metadatas'][0][0]['source']}

Ecco il paragrafo più significativo:
{results['documents'][0][0]}

Ti lascio tutto qui:
{results['metadatas'][0][0]['info']}
"""


# ============================================================
# 9. CREAZIONE DEL PROMPT
# ============================================================

prompt = f"""
Dato il seguente contesto:

{context}

Rispondi alla domanda dell'utente:

{user_question}

Spiega che nel file individuato c'è il profilo più adatto.

Argomenta la scelta utilizzando il contenuto
del testo individuato nel contesto.
"""


# ============================================================
# 10. CREAZIONE CLIENT OPENAI
# ============================================================

client = OpenAI(api_key=openai_key)


# ============================================================
# 11. INVIO DEL PROMPT AL MODELLO
# ============================================================

completion = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "developer",
            "content": (
                "Sei un assistente HR, specializzato "
                "nella ricerca di profili professionali."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
)


# ============================================================
# 12. STAMPA DELLA RISPOSTA
# ============================================================

print("\nRISPOSTA DEL RAG:\n")

print(completion.choices[0].message.content)