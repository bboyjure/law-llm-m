#!/usr/bin/env python
# coding: utf-8

# In[1]:


from dotenv import load_dotenv
load_dotenv()


# In[2]:


from langchain_docling.loader import DoclingLoader
from langchain_core.documents import Document


# In[3]:


import torch;

print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))


# In[4]:


loader = DoclingLoader(file_path="ZAKO7556_NPB8.pdf")  # Also accepts URLs
docs = loader.load()


# In[5]:


print(len(docs))
print(docs[0].page_content[:500])
print(docs[0].metadata)


# In[6]:


def flatten(doc):
    dl = doc.metadata.get("dl_meta", {})
    pages = sorted({p["page_no"] for item in dl.get("doc_items", []) for p in item.get("prov", [])})
    return Document(
        page_content=doc.page_content,
        metadata={
            "source": doc.metadata.get("source", ""),
            "pages": ", ".join(map(str, pages)),
            "headings": " > ".join(dl.get("headings", []) or []),
        },
    )


# In[7]:


clean_docs = [flatten(d) for d in docs]
print(clean_docs[0].metadata)


# In[8]:


from langchain_huggingface import HuggingFaceEmbeddings


# In[9]:


embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True},
)  # number of chunks, 1024


# In[10]:


from langchain_chroma import Chroma


# In[11]:


# Remove the old collection, if one exists, so a rerun doesn't add duplicates
Chroma(
    persist_directory="data/chroma",
    collection_name="zakoni",
    embedding_function=embeddings,
).delete_collection()

# Create it again from the current documents
vectorstore = Chroma.from_documents(
    clean_docs, embeddings,
    persist_directory="data/chroma",
    collection_name="zakoni",
)
print(vectorstore._collection.count())


# In[12]:


results = vectorstore.similarity_search_with_score("Kdo je zavezanec po tem zakonu?", k=4)
for doc, score in results:
    print(f"[str. {doc.metadata['pages']}] {doc.metadata['headings']}  (score {score:.3f})")
    print(doc.page_content[:300], "\n---")

