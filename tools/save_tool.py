from datetime import datetime
from langchain_core.tools import Tool
from pathlib import Path

def save_to_txt(data: str, filename: str = None) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    output_dir = Path(__file__).resolve().parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    if filename is None:
        filename = output_dir / "research_output.txt"
    else:
        filename = Path(filename)

    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data successfully saved to {filename}"

save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves structured research data to a text file inside /outputs.",
)
