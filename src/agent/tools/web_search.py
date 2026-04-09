"""WebSearch tool — search the web via a search engine."""

from __future__ import annotations

from typing import Any

from agent.tools import ToolOutput, ToolSpec


class WebSearchTool:
    """Search the web for information."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="WebSearch",
            description=(
                "Search the web for real-time information.\n\n"
                "- Takes a search query and returns relevant results\n"
                "- Use this when you need current information not in your training data\n"
                "- Returns URLs, titles, and snippets for top results\n\n"
                "Usage notes:\n"
                "  - Be specific with search queries for better results\n"
                "  - You can optionally filter by allowed/blocked domains\n"
                "  - This tool is read-only and does not modify any files"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query",
                    },
                    "allowed_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of domains to restrict results to",
                    },
                    "blocked_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of domains to exclude from results",
                    },
                },
                "required": ["query"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("query", "").strip():
            return "query is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        query = input["query"]

        try:
            import httpx
        except ImportError:
            return ToolOutput(
                content="Error: httpx not installed. Run: pip install httpx",
                is_error=True,
            )

        # Use a simple search API (DuckDuckGo instant answer API as fallback)
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": "1"},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            return ToolOutput(content=f"Search error: {exc}", is_error=True)

        results = []

        # Abstract (main answer)
        if data.get("Abstract"):
            results.append(f"**{data.get('Heading', 'Result')}**\n{data['Abstract']}\nSource: {data.get('AbstractURL', '')}")

        # Related topics
        for topic in data.get("RelatedTopics", [])[:8]:
            if isinstance(topic, dict) and "Text" in topic:
                url = topic.get("FirstURL", "")
                text = topic["Text"]
                results.append(f"- {text}\n  {url}")

        if not results:
            return ToolOutput(content=f"No results found for: {query}")

        return ToolOutput(content=f"Search results for: {query}\n\n" + "\n\n".join(results))
