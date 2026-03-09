from dotenv import load_dotenv
load_dotenv()

import uuid
from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper, WikipediaAPIWrapper
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
import streamlit as st
from langchain_community.tools import WikipediaQueryRun, Tool


# **IMPORTANT: "search" hai jo tool nhi hai, tool hai jo "search" ke andar hai
llm = ChatGroq(model="openai/gpt-oss-20b",streaming=True)
search = GoogleSerperAPIWrapper()

search_tool = Tool(
    name="google_search",
    description="Search Google for recent information",
    func=search.run
)

wiki = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper()
)

if "memory" not in st.session_state:            
    st.session_state.memory = MemorySaver()     # **IMP: 1st problem
    st.session_state.history = []               # **IMP: 2nd problem

agent = create_agent(
    model=llm,
    tools=[search_tool, wiki],
    system_prompt="""You are an intelligent AI research assistant.
    You can search Google for recent information and Wikipedia for factual knowledge.
    Use tools when necessary to provide accurate answers.""",
    checkpointer=st.session_state.memory
)



# Building Web Browser
st.title("🔎 AI Research Assistant")

for message in st.session_state.history:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

query = st.chat_input("Ask Anything ?")
if query:
    st.chat_message("user").markdown(query)
    st.session_state.history.append({"role":"user","content":query})

    response = agent.stream(
        {"messages":[{"role":"user","content":query}]},
        {"configurable":{"thread_id":"asd123"}},
        stream_mode="messages"
    )

    ai_container = st.chat_message("ai")
    with ai_container:
        space = st.empty()      # refers to "ai_container"
        message = ""
        
        for chunk in response:
            message = message + chunk[0].content
            space.write(message)

        st.session_state.history.append({"role":"ai","content":message})