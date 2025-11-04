from langchain_core.tools import Tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

api_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=500)
wiki_query = WikipediaQueryRun(api_wrapper=api_wrapper)

wiki_tool = Tool(
    name="wikipedia",
    func=wiki_query.run,
    description="Search Wikipedia for encyclopedic knowledge on a topic.",
)