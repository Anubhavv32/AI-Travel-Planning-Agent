import asyncio
import os;
import operator;
from typing import Annotated, List, TypedDict
from uuid import uuid4
import psycopg;
from psycopg.rows import dict_row
from langgraph.graph import StateGraph, START, END;
from langgraph.checkpoint.postgres import PostgresSaver;
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, AnyMessage
);
from langchain_groq import ChatGroq
# from tools.tavily_tool import tavily_search;
from mcp_clients import (
    tavily_mcp_search,
    aviation_mcp_call,
    get_airlines,
    get_airports,
    weather_mcp_search,
    forecast_mcp_search,
    extract_destination
    );
# from tools.flight_tool import search_flights;

from dotenv import load_dotenv;
load_dotenv();

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    reasoning_effort="low",
    max_tokens=16000,
    timeout=30,
    max_retries=2,
)
DATABASE_URL = os.getenv("DATABASE_URL");

class TravelState(TypedDict):
    message: Annotated[List[AnyMessage], operator.add];
    user_query: str;
    hotel_results: str;
    flight_results: str;
    itinerary: str;
    llm_calls: int;
    weather_results: str;

# def flight_agent(state: TravelState) -> TravelState:
#     print("Searching flights...", flush=True)
#     query = state["user_query"];
#     flight_results = search_flights(query);
#     state["flight_results"] = flight_results;
#     state["llm_calls"] = state.get("llm_calls", 0) + 1;
#     state["message"] = [AIMessage(content=f"Flight search results for '{query}':\n{flight_results}")];
#     return state;



# Flight Tool Router Prompt
FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Generate:

1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
"""



# Flight Agent
def flight_agent(state: TravelState):
    print("\nINSIDE FLIGHT AGENT\n")

    query = state["user_query"]

    try:

        airports = asyncio.run(
            aviation_mcp_call(
                "list_airports"
            )
        )

        airlines = asyncio.run(
            aviation_mcp_call(
                "list_airlines"
            )
        )

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            airport_data=str(airports)[:3000],
            airline_data=str(airlines)[:3000]
        )

        response = llm.invoke([
            SystemMessage(
                content="You are an expert travel flight planner."
            ),
            HumanMessage(content=prompt)
        ])

        flight_data = response.content

    except Exception as e:

        flight_data = f"Flight information unavailable: {str(e)}"

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(
                content="Flight recommendations generated"
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }



def hotel_agent(state: TravelState) -> TravelState:
    print("Searching hotels...", flush=True)
    query = state["user_query"];
    #hotel_results = tavily_search(query);

    hotel_results = asyncio.run(tavily_mcp_search(query))

    state["hotel_results"] = hotel_results;
    state["llm_calls"] = state.get("llm_calls", 0) + 1;
    state["message"] = [AIMessage(content=f"Hotel search results for '{query}':\n{hotel_results}")];
    return state;

def prompt_excerpt(value: object, byte_limit: int) -> str:
    text = str(value)
    encoded = text.encode("utf-8")
    if len(encoded) <= byte_limit:
        return text
    marker = "\n[Excerpt truncated]"
    return encoded[:byte_limit - len(marker)].decode("utf-8", errors="ignore") + marker


def itinerary_agent(state: TravelState) -> TravelState:
    print("Drafting the itinerary...", flush=True)
    # Use UTF-8 byte limits to leave room for the completion within Groq's TPM budget.
    query = prompt_excerpt(state["user_query"], 1000)
    flight_results = prompt_excerpt(state.get("flight_results", ""), 1700)
    hotel_results = prompt_excerpt(state.get("hotel_results", ""), 2600)
    weather_results = prompt_excerpt(state.get("weather_results", ""), 1000)
    itinerary = f"""
        Draft an itinerary for this request: {query}
        Include the relevant flight and hotel details, prices, and source links
        from the results when available. Flag missing details.

        Flights:
        {flight_results}

        Hotels:
        {hotel_results}

        weather:
        {weather_results}
    """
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

def weather_agent(state: TravelState):

    city = extract_destination(state["user_query"])

    weather_data = asyncio.run(
        weather_mcp_search(city)
    )

    forecast_data = asyncio.run(
        forecast_mcp_search(city)
    )

    return {
        "weather_results": f"""
        Current Weather:
        {weather_data}

        Forecast:
        {forecast_data}
        """,
        "messages": [
            AIMessage(
                content="Weather information fetched"
            )
        ]
    }


graph = StateGraph(TravelState);
graph.add_node('flight_agent', flight_agent);
graph.add_node('hotel_agent', hotel_agent);
graph.add_node('itinerary_agent', itinerary_agent);
graph.add_node('weather_agent', weather_agent);

graph.add_edge(START, 'flight_agent');
graph.add_edge('flight_agent', 'hotel_agent');
graph.add_edge('hotel_agent', 'weather_agent');
graph.add_edge('weather_agent', 'itinerary_agent');
graph.add_edge('itinerary_agent', END);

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
    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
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
