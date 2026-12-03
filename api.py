#!/usr/bin/env python
# coding: utf-8

# In[1]:
from dotenv import load_dotenv
load_dotenv()


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from uuid import UUID, uuid4
from decode import chat
# In[4]:


app = FastAPI(title="Chat API")
# Temporary in-memory storage
users = {}
threads = {}


# Request models
class LoginRequest(BaseModel):
    username: str
    password: str


class ChatRequest(BaseModel):
    message: str


# In[5]:


# LOGIN
@app.post("/login")
def login(request: LoginRequest):
    # TODO: Replace with actual authentication

    user_uuid = uuid4()

    users[str(user_uuid)] = {
        "username": request.username
    }

    return {
        "user_uuid": str(user_uuid)
    }


# CREATE NEW CHAT THREAD
@app.post("/chat/new")
def new_chat(user_uuid: UUID, request: ChatRequest):

    user_id = str(user_uuid)

    if user_id not in users:
        raise HTTPException(status_code=401, detail="Invalid user")

    thread_uuid = uuid4()
    thread_id = str(thread_uuid)

    # Call your decoder
    threads[thread_id] = {
        "user_uuid": user_id
    }

    response = chat(request.message, thread_id)

    return {
        "thread_uuid": thread_id,
        "answer": response["answer"],
        "sources": response["sources"]
    }


# CONTINUE EXISTING CHAT THREAD
@app.post("/chat/{thread_uuid}")
def continue_chat(
    thread_uuid: UUID,
    user_uuid: UUID,
    request: ChatRequest
):

    user_id = str(user_uuid)
    thread_id = str(thread_uuid)

    if user_id not in users:
        raise HTTPException(status_code=401, detail="Invalid user")

    if thread_id not in threads:
        raise HTTPException(status_code=404, detail="Thread not found")

    if threads[thread_id]["user_uuid"] != user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    # Call your decoder with the existing thread UUID
    response = chat(request.message, thread_id)

    return {
        "thread_uuid": thread_id,
        "answer": response["answer"],
        "sources": response["sources"]
    }


@app.get("/")
def root():
    return {"status": "API is running"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)