from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from agent.research_agent import build_research_agent
from models.research_response import ResearchResponse
from tools.all_tools import get_tools 


def gather_data(query: str, tools) -> str:
    search_tool = next(t for t in tools if t.name == "search")
    wiki_tool = next(t for t in tools if t.name == "wikipedia")

    search_results = search_tool.run(query)
    wiki_results = wiki_tool.run(query)

    return f"""
    Data gathered from tools:
    --- SEARCH RESULTS ---
    {search_results}

    --- WIKIPEDIA RESULTS ---
    {wiki_results}
    """


def summarize(agent, llm, combined_info: str) -> str:
    query_wrapper = f"""
    You are provided with information gathered from web search and Wikipedia.

    {combined_info}

    Now summarize this information in a detailed, well-written research report.
    """

    response = agent.invoke({"messages": [HumanMessage(content=query_wrapper)]},
                            return_intermediate_steps=True)
    return response["messages"][-1].content


def structure_response(llm, final_answer: str) -> ResearchResponse:
    structured_llm = llm.with_structured_output(ResearchResponse)
    return structured_llm.invoke(
        f"""
        Convert the following answer into the structured ResearchResponse format.
        Tools used: ['search', 'wikipedia'].

        Final answer:
        {final_answer}
        """
    )


def main():
    load_dotenv()
    tools = get_tools()  
    llm, agent = build_research_agent(tools)

    user_query = input("Enter your research query: ")
    print("\nFetching research data using tools...\n")

    combined_info = gather_data(user_query, tools)
    final_answer = summarize(agent, llm, combined_info)

    print("\n" + "=" * 60)
    print("Agent output:\n", final_answer)
    print("=" * 60)

    structured_response = structure_response(llm, final_answer)
    print("\nStructured output:")
    print(structured_response)

    save_tool = next(t for t in tools if t.name == "save_text_to_file")
    save_tool.run(final_answer)
    print("\n✅ Research output saved to 'research_output.txt'")


if __name__ == "__main__":
    main()
