import os
import chromadb
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
os.environ["GROQ_API_KEY"]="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"
llm=ChatGroq(
    temperature=0,
    model_name="llama-3.1-8b-instant"
)
support_docs = [
    "To reset your password go to Settings, click Account, and select Reset Password.",
    "Refund requests must be submitted within 7 days of purchase.",
    "Users can upgrade their subscription plan from the Billing section.",
    "If you forgot your password you can reset it using the email verification link.",
    "Customer support is available 24/7 through chat and email."
]
client=chromadb.Client()
collection=client.get_or_create_collection("support_knowledge")
collection.add(
    documents=support_docs,
    ids=[f"id{i}" for i in range(len(support_docs))]
)
vector_results=collection.query(
    query_texts=query,
    n_results=5
)
vector_docs=vector_results["documents"][0]
keywords=query.lower().split()
keyword_docs=[
    doc for doc in support_docs
    if any(keyword in doc.lower() for keyword in keywords)
]
hybrid_docs=list(set(vector_docs+keyword_docs))
print("hybrid retrieved documents:\n")
for d in hybrid_docs:
  print("-",d)
  rerank_prompt=PromptTemplate.from_template(
    """
     user Query:
     {query}
     documents:
     {docs}
     Rank these documents from most relevant to least relevant for answering the query
     Return the ranked list .
     """
)
rerank_chain=rerank_prompt | llm
reranked_output=rerank_chain.invoke({
    "query": query,
    "docs": (hybrid_docs)
})
print("\n reranked documents;\n")
print(reranked_output.content)
final_prompt=PromptTemplate.from_template(
    """
    You are a customer AI assistant
    Answer the user question ussing the context below
    context:
    {context}
    user question:
    {query}

    provide a clean helpfull answer
    """
)
rag_chain=final_prompt | llm
response = rag_chain.invoke({
    "context": hybrid_docs,
    "query": query
})
print("\n Final Aaswer;\n")
print(response.content)