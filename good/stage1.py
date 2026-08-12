import os
import chromadb
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

os.environ["GROQ_API_KEY"] = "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"

llm = ChatGroq(temperature=0, model_name="llama-3.1-8b-instant")

client = chromadb.Client()
collection = client.get_or_create_collection("jobs_collection")

collection.add(documents=[
        "Machine Learning and python ai solutions",
        "wordpress website development",
        "magento e-commerace platform developmeent"],
        metadatas=[
            {"links" : "https://example.com/ml-python protfolio"},
            {"links" : "https://example.com/wordpress-portfolio"},
            {"links" : "https://example.com/magneto-portfolio"}
        ],
        ids=["doc1","doc2","doc3"]
)
json_res=[
    {
        "title":"Ai engineer",
        "skills":["python","machine learning","deep learning"],
        "discription":"Responsible for developing and implementing AI models and algorithms to solve complex problems.",
        "salary":"$120,000 - $150,000",}
]
job=json_res[0]
raw_links=collection.query(
    query_texts=job["skills"],
    n_results=2
).get("metadatas", [])
clean_links=[item["links"] for group in raw_links for item in group]
unique_links=list(set(clean_links))
# 8️⃣ Prompt
prompt_email = PromptTemplate.from_template(
    """
    ### JOB DESCRIPTION:
    {job_description}
    
    ### INSTRUCTION:
    You are Mohan, a business development executive at AtliQ.
    AtliQ is an AI & Software Consulting company dedicated to facilitating
    the seamless integration of business processes through automated tools. 
    Over our experience, we have empowered numerous enterprises 
    with tailored solutions, fostering scalability, 
    process optimization, cost reduction, and heightened overall efficiency. 
    Your job is to write a cold email to the client regarding the 
    job mentioned above describing the capability of AtliQ 
    in fulfilling their needs.
    Also add the most relevant ones from the following links
    to showcase Atliq's portfolio: {link_list}
    Remember you are Mohan, BDE at AtliQ. 
    Do not provide a preamble.
    ### EMAIL (NO PREAMBLE):
    """
)
chain_email= prompt_email | llm
res= chain_email.invoke({"job_description": job["discription"], "link_list": unique_links})
print(res.content)