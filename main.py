import os;
import operator;
import ormsgpack
from typing import Annotated, List, TypedDict
import psycopg;
from psycopg.rows import dict_row
from langgraph.graph import StateGraph, START, END;
from langgraph.checkpoint.postgres import PostgresSaver;
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, AnyMessage
);
from langchain_groq import ChatGroq
from tools.tavily_tool import tavily_search;
from tools.flight_tool import search_flights;

from dotenv import load_dotenv;
load_dotenv();

llm = ChatGroq(model="openai/gpt-oss-120b", reasoning_effort="low", timeout=30, max_retries=0)
DATABASE_URL = os.getenv("DATABASE_URL");

class TravelState(TypedDict):
    message: Annotated[List[AnyMessage], operator.add];
    user_query: str;
    hotel_results: str;
    flight_results: str;
    itinerary: str;
    llm_calls: int;

def flight_agent(state: TravelState) -> TravelState:
    print("Searching flights...", flush=True)
    query = state["user_query"];
    flight_results = search_flights(query);
    state["flight_results"] = flight_results;
    state["llm_calls"] = state.get("llm_calls", 0) + 1;
    state["message"] = [AIMessage(content=f"Flight search results for '{query}':\n{flight_results}")];
    return state;

def hotel_agent(state: TravelState) -> TravelState:
    print("Searching hotels...", flush=True)
    query = state["user_query"];
    hotel_results = tavily_search(query);
    state["hotel_results"] = hotel_results;
    state["llm_calls"] = state.get("llm_calls", 0) + 1;
    state["message"] = [AIMessage(content=f"Hotel search results for '{query}':\n{hotel_results}")];
    return state;

def itinerary_agent(state: TravelState) -> TravelState:
    print("Drafting the itinerary...", flush=True)
    query = state["user_query"];
    flight_results = state.get("flight_results", "");
    hotel_results = state.get("hotel_results", "");
    itinerary = f"Based on your query '{query}', here are the flight and hotel options:\n\nFlights:\n{flight_results}\n\nHotels:\n{hotel_results}";
    response = llm.invoke(
        [
            SystemMessage(content="You are a expert travel assistant that helps users plan their trips."),
            HumanMessage(content=itinerary)
        ]
    );
    
    state["itinerary"] = response.content;
    state["llm_calls"] = state.get("llm_calls", 0) + 1;
    state["message"] = [AIMessage(content=response.content)];
    return state;

def final_agent(state: TravelState) -> TravelState:
    print("Finalizing the itinerary...", flush=True)
    prompt=f"""
        You are a travel assistant that helps users plan their trips.
        Generate final itinerary based on the following flight and hotel results:
        Flight Results:
        {state.get("flight_results", "")}
        Hotel Results:
        {state.get("hotel_results", "")}
        Itinerary:
        {state.get("itinerary", "")}
    """
    response = llm.invoke(
        [
            SystemMessage(content="You are a expert travel assistant that helps users plan their trips."),
            HumanMessage(content=prompt)
        ]
    );
    state["message"] = [AIMessage(content=f"Final Itinerary:\n{response.content}")];
    state["llm_calls"] = state.get("llm_calls", 0) + 1;
    return state;

graph = StateGraph(TravelState);
graph.add_node('flight_agent', flight_agent);
graph.add_node('hotel_agent', hotel_agent);
graph.add_node('itinerary_agent', itinerary_agent);
graph.add_node('final_agent', final_agent);

graph.add_edge(START, 'flight_agent');
graph.add_edge('flight_agent', 'hotel_agent');
graph.add_edge('hotel_agent', 'itinerary_agent');
graph.add_edge('itinerary_agent', 'final_agent');
graph.add_edge('final_agent', END);

print("Connecting to PostgreSQL and checking checkpoint storage...", flush=True)
__con = psycopg.connect(
    DATABASE_URL,
    connect_timeout=10,
    autocommit=True,
    prepare_threshold=0,
    row_factory=dict_row,
)
checkpointer = PostgresSaver(__con);
checkpointer.setup();


app = graph.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    config = {
        "configurable": {
            "thread_id": "user_anubhav"
        }
    }

    user_input = input("Enter travel request: ")

    result = app.invoke(
        {
            "message": [
                HumanMessage(content=user_input)
            ],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "llm_calls": 0
        },
        config=config
    )

    print("\nFINAL RESPONSE:\n")

    print(result["message"][-1].content)
