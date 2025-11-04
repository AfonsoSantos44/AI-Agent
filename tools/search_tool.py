from langchain_core.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun

# Web search tool using DuckDuckGo
search = DuckDuckGoSearchRun()

search_tool = Tool(
    name="search",
    func=search.run,
    description="Search the web for current and general information.",
)
