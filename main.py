# main.py

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from pathlib import Path
from agent.research_agent import build_research_agent
from models.research_response import ResearchResponse
from tools.all_tools import get_tools
import os
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


class ResearchSession:
    def __init__(self):
        load_dotenv(dotenv_path=Path(__file__).parent / ".env")
        self.tools = get_tools()
        self.llm, self.agent = build_research_agent(self.tools)

        self.search_tool = self._get_tool("search")
        self.wiki_tool = self._get_tool("wikipedia")
        self.save_tool = self._get_tool("save_text_to_file")

    def _get_tool(self, name: str):
        tool = next((t for t in self.tools if t.name == name), None)
        if not tool:
            raise RuntimeError(f"Required tool '{name}' not found in available tools.")
        return tool

  
    def gather_data(self, query: str) -> str:
        logging.info("Gathering data from search and Wikipedia tools...")
        try:
            with ThreadPoolExecutor() as executor:
                search_future = executor.submit(self.search_tool.run, query)
                wiki_future = executor.submit(self.wiki_tool.run, query)
                search_results = search_future.result()
                wiki_results = wiki_future.result()
        except Exception as e:
            raise RuntimeError(f"Error while running tools: {e}")

        combined = f"""
        --- SEARCH RESULTS ---
        {search_results}

        --- WIKIPEDIA RESULTS ---
        {wiki_results}
        """
        return combined

 
    def summarize(self, combined_info: str) -> str:
        prompt = f"""
        You are an expert research analyst. Using the information below collected
        from web searches and Wikipedia, produce a comprehensive, factual, and
        well-structured summary. Highlight key findings, context, and relationships.

        DATA:
        {combined_info}

        Output as coherent paragraphs, not lists.
        """

        try:
            response = self.agent.invoke(
                {"messages": [HumanMessage(content=prompt)]},
                return_intermediate_steps=False,
            )
            summary = response["messages"][-1].content.strip()
        except Exception as e:
            raise RuntimeError(f"Error while summarizing: {e}")

        if not summary:
            summary = "No meaningful information could be generated from the gathered data."

        return summary

  
    def structure_response(self, final_answer: str) -> ResearchResponse:
        structured_llm = self.llm.with_structured_output(ResearchResponse)
        try:
            structured_response = structured_llm.invoke(
                f"""
                Convert the following answer into the structured ResearchResponse format.
                Tools used: ['search', 'wikipedia'].

                Final answer:
                {final_answer}
                """
            )
        except Exception as e:
            raise RuntimeError(f"Error structuring response: {e}")
        return structured_response

   
    def save_outputs(self, final_answer: str, structured_response: ResearchResponse):
        output_dir = Path(__file__).parent / "outputs"
        output_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        text_path = output_dir / f"research_output_{timestamp}.txt"
        self.save_tool.run(final_answer, filename=str(text_path))
        logging.info(f"Research text output saved to '{text_path}'")

        json_path = output_dir / f"research_output_{timestamp}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(structured_response.model_dump(), f, indent=4, ensure_ascii=False)
        logging.info(f"Structured JSON output saved to '{json_path}'")



def main():
    parser = argparse.ArgumentParser(description="Run a research query using LLM tools.")
    parser.add_argument("--query", required=True, help="Research query to execute.")
    args = parser.parse_args()

    session = ResearchSession()
    logging.info(f"Running research query: {args.query!r}")

    combined_info = session.gather_data(args.query)
    final_answer = session.summarize(combined_info)

    logging.info("=" * 60)
    logging.info("Agent output:\n" + final_answer)
    logging.info("=" * 60)

    structured_response = session.structure_response(final_answer)
    logging.info("Structured output:\n%s", structured_response)

    session.save_outputs(final_answer, structured_response)


if __name__ == "__main__":
    main()
