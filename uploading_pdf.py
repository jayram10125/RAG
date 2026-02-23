from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
import json
from dotenv import load_dotenv
import os   
load_dotenv()

# uploading the multiple pdf's
docs = (
    PyPDFLoader("Amit_Sihag.pdf").load()
    + PyPDFLoader("ShantDevShukla.pdf").load()
    + PyPDFLoader("Shweta_Tayal.pdf").load()
    + PyPDFLoader("Vipin_Mittal.pdf").load()
)


#  apply cleaning function to the page content of each document
import re
import unicodedata

def clean_text(text):
    
    # 1. Normalize unicode (very important)
    text = unicodedata.normalize("NFKD", text)

    # 2. Remove square boxes and special bullet characters
    text = re.sub(r"[■□▪▢▣▤▥▦▧▨▩◻◼◽◾◆◇◈◉○●◘◙◦]", " ", text)
    
    # Remove special bullets like   etc.
    text = re.sub(r"[•●◦▪■□]", " ", text)

    # 3. Remove non-printable / control characters
    text = re.sub(r"[\x00-\x1F\x7F-\x9F]", " ", text)

    # 4. Remove weird unicode symbols but keep useful chars
    text = re.sub(r"[^\x00-\x7F]+", " ", text)

    # 5. Fix broken words across lines
    text = re.sub(r"-\n", "", text)

    # 6. Replace multiple newlines with single newline
    text = re.sub(r"\n+", "\n", text)

    # 7. Replace multiple spaces with single space
    text = re.sub(r"[ \t]+", " ", text)

    # 8. Strip leading/trailing whitespace
    text = text.strip()

    return text


# Apply cleaning
for doc in docs:
    doc.page_content = clean_text(doc.page_content)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# extracting metedata
def extract_metadata(text):

    prompt = f"""
    You are an expert document analyzer.

    Analyze the document and extract important metadata.

    Return ONLY valid JSON.

    Rules:

    1. Identify document_type (resume, invoice, report, legal, book, article, other, etc.)

    2. Extract any names of people, companies, organizations, etc

    3. Extract section headings if present

    4. Extract important keywords/topics

    5. Extract dates if present

    6. Extract any unique identifiers (invoice number, employee id, etc.)

    Return JSON format:

    {{
    "document_type": "",
    "entities": {{
        "persons": [],
        "organizations": []
    }},
    "sections": [],
    "keywords": [],
    "dates": [],
    "summary": ""
    }}

    Document:
    {text}
    """

    response = llm.invoke(prompt)

    try:
        return json.loads(response.content)
    except:
        return {}

# extract metadata from first page of each resume
metadata = extract_metadata(docs[0].page_content)

# attach metadata to all docs
for doc in docs:
    doc.metadata.update(metadata)

# print(len(docs))

# for i in range(18):
#     print(docs[i].page_content)
#     print("-" * 50)
#     print(docs[i].metadata)
#     print("=" * 100)

parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=100
)

parent_chunks = parent_splitter.split_documents(docs)

child_chunks = []

for parent in parent_chunks:

    children = child_splitter.split_documents([parent])

    for child in children:

        child.metadata["parent_id"] = id(parent)

        child_chunks.append(child)

# print("Total child chunks:", len(child_chunks))
# print("Sample child chunk content:", child_chunks[0].page_content)
# print("*" * 50)
# print("Sample parent chunk content:", parent_chunks[0].page_content)
# print("-" * 50)
# print("Sample child chunk metadata:", child_chunks[0].metadata) 
# print("/" * 50)
# print("Sample parent chunk metadata:", parent_chunks[0].metadata) 
# print("parent chunk content:", len(parent_chunks))
# print("#" * 50)

# Now Applying embedding 
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large"
)


# Vector Database (FAISS)
vectorstore = FAISS.from_documents(
    child_chunks,
    embedding_model
)


#STEP 7 — Query Rewrite
def rewrite_query(query):

    prompt = f"""
Rewrite this query to improve retrieval.

Query:
{query}

Return ONLY the rewritten query as plain text.
"""

    try:

        response = llm.invoke(prompt)

        if response is None:
            return query

        if response.content is None:
            return query

        rewritten = response.content.strip()

        if rewritten == "":
            return query

        return rewritten

    except Exception as e:

        print("Rewrite error:", e)

        return query


# Hybrid Search


tokenized_docs = [doc.page_content.split() for doc in child_chunks]

bm25 = BM25Okapi(tokenized_docs)

def hybrid_search(query, k=5):

    if query is None:
        raise ValueError("Query is None")

    semantic = vectorstore.similarity_search(query, k=k)

    keyword_scores = bm25.get_scores(query.split())

    keyword_docs = [
        child_chunks[i]
        for i in sorted(
            range(len(keyword_scores)),
            key=lambda i: keyword_scores[i],
            reverse=True
        )[:k]
    ]

    return semantic + keyword_docs





# Reranker

def rerank(query, docs):

    scored = []

    query_lower = query.lower()

    for doc in docs:

        content = doc.page_content or ""

        score = content.lower().count(query_lower)

        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)

    return [doc for score, doc in scored[:5]]


# Context Builder

def build_context(docs):

    context = ""

    for doc in docs:

        context += "\n\n" + doc.page_content

    return context


# Final Answer
def answer_query(query):

    rewritten = rewrite_query(query)

    print("Original Query:", query)
    print("Rewritten Query:", rewritten)

    retrieved = hybrid_search(rewritten)

    print("Retrieved docs:", len(retrieved))

    reranked = rerank(rewritten, retrieved)

    context = build_context(reranked)

    response = llm.invoke(f"""
Answer based on context:
select and answer only based on the information present in the context.
Do not use any information outside of the context.


Context:
{context}

Question:
{query}
""")

    return response.content




# Run Query

query = "What are the technical skills of Shant Dev Shukla?"

result = answer_query(query)

print(result)


