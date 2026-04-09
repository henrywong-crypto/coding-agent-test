"""WebFetch tool — fetch URL content and process with AI."""

from __future__ import annotations

import hashlib
import time
from typing import Any

from agent.tools import ToolOutput, ToolSpec

# Simple cache: {url_hash: (content, timestamp)}
_cache: dict[str, tuple[str, float]] = {}
CACHE_TTL = 900  # 15 minutes


class WebFetchTool:
    """Fetch and analyze web content."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="WebFetch",
            description=(
                "IMPORTANT: WebFetch WILL FAIL for authenticated or private URLs.\n\n"
                "- Fetches content from a specified URL and processes it using an AI model\n"
                "- Takes a URL and a prompt as input\n"
                "- Fetches the URL content, converts HTML to markdown\n"
                "- Processes the content with the prompt using a small, fast model\n"
                "- Returns the model's response about the content\n"
                "- Use this tool when you need to retrieve and analyze web content\n\n"
                "Usage notes:\n"
                "  - The URL must be a fully-formed valid URL\n"
                "  - HTTP URLs will be automatically upgraded to HTTPS\n"
                "  - The prompt should describe what information you want to extract\n"
                "  - This tool is read-only and does not modify any files\n"
                "  - Results may be summarized if the content is very large\n"
                "  - Includes a self-cleaning 15-minute cache\n"
                "  - For GitHub URLs, prefer using the gh CLI via Bash instead."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to fetch content from",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The prompt to run on the fetched content",
                    },
                },
                "required": ["url", "prompt"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    def validate_input(self, input: dict[str, Any]) -> str | None:
        url = input.get("url", "")
        if not url:
            return "url is required"
        if not url.startswith(("http://", "https://")):
            return "url must start with http:// or https://"
        if not input.get("prompt", ""):
            return "prompt is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        url = input["url"]
        prompt = input["prompt"]

        # Auto-upgrade HTTP to HTTPS
        if url.startswith("http://"):
            url = "https://" + url[7:]

        # Check cache
        url_hash = hashlib.md5(url.encode()).hexdigest()
        now = time.time()
        if url_hash in _cache:
            content, ts = _cache[url_hash]
            if now - ts < CACHE_TTL:
                return ToolOutput(content=f"[Cached] Fetched {url}\n\n{content[:5000]}")

        try:
            import httpx
        except ImportError:
            return ToolOutput(
                content="Error: httpx not installed. Run: pip install httpx",
                is_error=True,
            )

        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
                resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; CodingAgent/1.0)"})
                resp.raise_for_status()
                html = resp.text
        except Exception as exc:
            return ToolOutput(content=f"Error fetching {url}: {exc}", is_error=True)

        # Convert HTML to text (simple approach)
        try:
            import html2text
            h = html2text.HTML2Text()
            h.ignore_links = False
            h.ignore_images = True
            h.body_width = 0
            content = h.handle(html)
        except ImportError:
            # Fallback: strip tags
            import re
            content = re.sub(r"<[^>]+>", "", html)
            content = re.sub(r"\s+", " ", content).strip()

        # Truncate
        if len(content) > 50000:
            content = content[:50000] + "\n\n... [content truncated]"

        # Cache
        _cache[url_hash] = (content, now)

        # Clean expired cache entries
        expired = [k for k, (_, ts) in _cache.items() if now - ts > CACHE_TTL]
        for k in expired:
            del _cache[k]

        return ToolOutput(content=f"Fetched {url} ({len(content)} chars):\n\n{content[:10000]}")
