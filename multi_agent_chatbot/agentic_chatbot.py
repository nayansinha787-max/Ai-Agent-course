import asyncio
import os
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gemini_compat import (
    build_run_config,
    format_agent_error,
    has_llm_api_key,
    load_project_env,
)

load_project_env()

import chainlit as cl
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from nutrition_agent import exa_search_mcp, nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent

_mcp_lock = asyncio.Lock()
_mcp_connected = False


async def _get_active_agent():
    """Connect to Exa MCP once if EXA_API_KEY is set, otherwise fall back without MCP."""
    global _mcp_connected
    if not os.environ.get("EXA_API_KEY"):
        return nutrition_agent.clone(mcp_servers=[])

    if _mcp_connected:
        return nutrition_agent

    async with _mcp_lock:
        if _mcp_connected:
            return nutrition_agent
        try:
            await exa_search_mcp.connect()
            _mcp_connected = True
            return nutrition_agent
        except Exception as exc:
            print(
                f"Warning: Exa Search MCP failed to connect ({exc}). "
                "Continuing without web search."
            )
            return nutrition_agent.clone(mcp_servers=[])


@cl.on_chat_start
async def on_chat_start():
    session_id = cl.user_session.get("id") or str(uuid.uuid4())
    session = SQLiteSession(f"conversation_history_{session_id}")
    cl.user_session.set("agent_session", session)
    active_agent = await _get_active_agent()
    cl.user_session.set("active_agent", active_agent)


@cl.on_message
async def on_message(message: cl.Message):
    if not has_llm_api_key():
        await cl.Message(
            content="Missing Gemini API key. Please set `GEMINI_API_KEY` (or `OPENAI_API_KEY`) in `.env` or your environment variables."
        ).send()
        return

    session = cl.user_session.get("agent_session")
    if session is None:
        session_id = cl.user_session.get("id") or str(uuid.uuid4())
        session = SQLiteSession(f"conversation_history_{session_id}")
        cl.user_session.set("agent_session", session)

    active_agent = cl.user_session.get("active_agent")
    if active_agent is None:
        active_agent = await _get_active_agent()
        cl.user_session.set("active_agent", active_agent)

    msg = cl.Message(content="")
    try:
        result = Runner.run_streamed(
            active_agent,
            message.content,
            session=session,
            run_config=build_run_config(),
        )

        async for event in result.stream_events():
            # Stream final message text to screen
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                print(event.data.delta, end="", flush=True)

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                async with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments
                    print(
                        f"\nTool call: {event.data.item.name} with args: {event.data.item.arguments}"
                    )

        await msg.update()
    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="Sorry, I can only answer questions about food and nutrition."
        ).send()
    except Exception as exc:
        await cl.Message(content=f"Error: {format_agent_error(exc)}").send()


if (
    os.getenv("CHAINLIT_AUTH_SECRET")
    and os.getenv("CHAINLIT_USERNAME")
    and os.getenv("CHAINLIT_PASSWORD")
):

    @cl.password_auth_callback
    def auth_callback(username: str, password: str):
        if (username, password) == (
            os.getenv("CHAINLIT_USERNAME"),
            os.getenv("CHAINLIT_PASSWORD"),
        ):
            return cl.User(
                identifier="Student",
                metadata={"role": "student", "provider": "credentials"},
            )
        return None
