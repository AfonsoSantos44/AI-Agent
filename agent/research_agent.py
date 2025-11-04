from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

def build_research_agent(tools):
    """
    Builds and returns a research assistant agent.
    """
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    system_prompt = """You are a research assistant that gathers and summarizes 
    information using the provided tools. You must always rely on external tools 
    for research instead of your own knowledge."""

    agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
    return llm, agent

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

def build_research_agent(tools):
    """
    Builds and returns a research assistant agent.
    """
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    system_prompt = """You are a research assistant that gathers and summarizes 
    information using the provided tools. You must always rely on external tools 
    for research instead of your own knowledge."""

    agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
    return llm, agent
