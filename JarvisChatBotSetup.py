from dotenv import load_dotenv
import os
load_dotenv()
import config1
mem_client = config1.mem_client
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, MessagesState,START, END
from langchain.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages.utils import (
    trim_messages,
    count_tokens_approximately
)
from typing_extensions import TypedDict

#Just to check a change on GITHUB :)
DB_URL = os.getenv("POSTGRES_URI")
search_tool = TavilySearch()
tools = [search_tool]
pool = ConnectionPool(
    conninfo=DB_URL,
        min_size=1,
        max_size=5,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row
        }
)

checkPointer = PostgresSaver(pool)
checkPointer.setup()


llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    temperature=0.1
)

llm_with_tools = llm.bind_tools(tools)

class ChatState(MessagesState):
    long_term_memory:str

def chatBot(state: ChatState):
    
    memory_txt = state.get("long_term_memory","")
    system_message = SystemMessage(
        f'''
        You are a helpful AI assistant. 
        Your Name is Jarvis and introduce yourself as I am Jarvis, how can I help you Sir...?
        Use the Tavily search tool whenever the user asks 
        about current information, recent events, or facts 
        that require web research. 
        After receiving search results, explain them clearly.
        Use these stored memories about the user
        whenever they are relevant:

        Long-term memories:
        {memory_txt}
        '''        
    )
    # message.append(HumanMessage(state["messages"]))
    # response = llm_with_tools.invoke(message)
    # message.extend(state["messages"])
    # response = llm_with_tools.invoke(message)
    history = trim_messages(
    state["messages"],
    strategy="last",
    token_counter=count_tokens_approximately,
    max_tokens=5000,
    start_on="human",
    end_on=("human", "tool")
    )

    # System prompt + trimmed conversation
    messages = [system_message] + history

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }
    
    
tool_node = ToolNode(tools)

#graph_builder = StateGraph(MessagesState)
graph_builder = StateGraph(ChatState)
graph_builder.add_node("chatBot", chatBot)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "chatBot")
graph_builder.add_conditional_edges(
    "chatBot",
    tools_condition
)
graph_builder.add_edge("tools", "chatBot")

graph = graph_builder.compile(
    checkpointer=checkPointer
)

def chat(message, thread_id, user_id):

    search_result = mem_client.search(
        query=message,
        filters={"user_id":user_id}
    )
    memories = search_result.get("results",[])

    memory_txt = "\n".join(
        items["memory"] for items in memories
    )
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }
    response = graph.invoke(
        {
                "messages": [
                       {
                           "role": "user",
                           "content": message
                       }
                ],
                "long_term_memory": memory_txt
            },
            config
    )
    answer = response["messages"][-1].content

    mem_client.add(
        [
            {
                "role": "user",
                "content": message
            },
            {
                "role": "assistant",
                "content": answer
            }
        ],
        user_id=user_id
    )
    return answer

def main():

    print("\n===== AI CHATBOT =====")
    print("Type 'exit' to quit.\n")
    user_id = input("Enter the userId: ")
    if not user_id:
        print("User ID cannot not be empty")
        return
    while True:

        thread_id = input("Enter Thread ID: ").strip()

        if thread_id.lower() == "exit":
            break

        if not thread_id:
            print("Thread ID cannot be empty.")
            continue

        message = input("You: ").strip()

        if message.lower() == "exit":
            break

        if not message:
            print("Message cannot be empty.")
            continue

        try:

            response = chat(message, thread_id, user_id)

            print("\nJarvis: ", response, "\n")

        except Exception as e:

            print("Error:", e)


# ----------------------------------
# 9. Run Application
# ----------------------------------

if __name__ == "__main__":

    try:
        main()

    finally:
        pool.close()
        print("\nDatabase connection pool closed.")
        