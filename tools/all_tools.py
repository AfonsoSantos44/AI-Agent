# tools/all_tools.py
def get_tools():
    """Return all available Tool objects lazily to avoid circular imports."""
    from .save_tool import save_tool
    from .search_tool import search_tool
    from .wiki_tool import wiki_tool

    # Return in whatever order you prefer
    return [search_tool, wiki_tool, save_tool]
