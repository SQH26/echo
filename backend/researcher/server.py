"""
Alex Researcher Service — local version using OpenAI or Anthropic instead of AWS Bedrock.
"""

import os
import logging
from datetime import datetime, UTC
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from agents import Agent, Runner, trace
from agents.extensions.models.litellm_model import LitellmModel

from context import get_agent_instructions, DEFAULT_RESEARCH_PROMPT
from mcp_servers import create_playwright_mcp_server
from tools import ingest_financial_document

logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
load_dotenv(override=True)

app = FastAPI(title="Alex Researcher Service (Local)")


class ResearchRequest(BaseModel):
    topic: Optional[str] = None


async def run_research_agent(topic: str = None) -> str:
    """Run the research agent locally."""
    query = f"Research this investment topic: {topic}" if topic else DEFAULT_RESEARCH_PROMPT

    # Use any LiteLLM-supported model — set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env
    MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    model = LitellmModel(model=MODEL)

    with trace("Researcher"):
        async with create_playwright_mcp_server(timeout_seconds=60) as playwright_mcp:
            agent = Agent(
                name="Alex Investment Researcher",
                instructions=get_agent_instructions(),
                model=model,
                tools=[ingest_financial_document],
                mcp_servers=[playwright_mcp],
            )
            result = await Runner.run(agent, input=query, max_turns=15)

    return result.final_output


@app.get("/")
async def root():
    return {"service": "Alex Researcher (Local)", "status": "healthy",
            "timestamp": datetime.now(UTC).isoformat()}


@app.post("/research")
async def research(request: ResearchRequest) -> str:
    try:
        return await run_research_agent(request.topic)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/research/auto")
async def research_auto():
    try:
        response = await run_research_agent(topic=None)
        return {"status": "success", "timestamp": datetime.now(UTC).isoformat(),
                "preview": response[:200] + "..." if len(response) > 200 else response}
    except Exception as e:
        return {"status": "error", "timestamp": datetime.now(UTC).isoformat(), "error": str(e)}


@app.get("/health")
async def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)