#!/usr/bin/env python
# coding: utf-8

# In[1]:


from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.tools import tool

# In[2]:


# 2. Embeddings: must be EXACTLY the same model and settings as in encode.ipynb
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True},
)

# In[3]:


# 3. Open the existing store (from_documents would re-insert everything)
vectorstore = Chroma(
    persist_directory="data/chroma",
    collection_name="zakoni",
    embedding_function=embeddings,
)

# In[4]:


print(vectorstore._collection.count())  # should print 452
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# In[5]:

@tool(response_format="content_and_artifact")
def search_law(query: str):
    """Search relevant legal documents."""

    docs = retriever.invoke(query)

    sources = [
        {
            "page": d.metadata.get("pages"),
            "heading": d.metadata.get("headings"),
            "content": d.page_content
        }
        for d in docs
    ]

    context = "\n\n".join(
        f"[str. {s['page']} | {s['heading']}]\n{s['content']}"
        for s in sources
    )

    return context, sources


# In[6]:


# 4. LLM
llm = ChatOllama(model="qwen3.5:9b", temperature=0)

# In[11]:


import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.agents.middleware import SummarizationMiddleware

conn = sqlite3.connect("data/chat_history.sqlite", check_same_thread=False)
checkpointer = SqliteSaver(conn)

# In[12]:


# 5. Memory + chat functions: the history / rewrite_question / chat code from my previous message
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    llm,
    tools=[search_law],
    system_prompt=(
        "Si pravni asistent. Za VSAKO vprašanje najprej uporabi orodje search_law, "
        "tudi pri nadaljnjih vprašanjih. Odgovarjaj samo na podlagi najdenega besedila "
        "in navedi stran ali člen. Če odgovora ni v besedilu, to jasno povej."
    ),
    checkpointer=checkpointer,  # memory
    middleware=[
        SummarizationMiddleware(
            model=llm,
            trigger=("tokens", 20000),
            # when history exceeds ~20k tokens...
            keep=("messages", 10),
            # ...keep the last 10 messages as they are, summarise the rest
        )
    ],
)


# In[13]:

def chat(message: str, thread_uuid: str) -> str:
    config = {
        "configurable": {
            "thread_id": str(thread_uuid)
        }
    }
    result = agent.invoke({"messages": [{"role": "user", "content": message}]}, config)
    answer = result["messages"][-1].content

    sources = []

    for msg in result["messages"]:
        if getattr(msg, "type", None) == "tool":
            artifact = getattr(msg, "artifact", None)
            if artifact:
                sources.extend(artifact)

    return {
        "answer": answer,
        "sources": sources
    }

# print(chat("Kakšne so obveznosti zakoncev?"))
# print(chat("In kaj velja, če se ločita?"))
