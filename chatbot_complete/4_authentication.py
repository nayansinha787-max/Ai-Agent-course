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
from agents import Runner, SQLiteSession
from nutrition_agent import nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent


@cl.on_chat_start
async def on_chat_start():
    session_id = cl.user_session.get("id") or str(uuid.uuid4())
    session = SQLiteSession(f"conversation_history_{session_id}")
    cl.user_session.set("agent_session", session)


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

    msg = cl.Message(content="")
    try:
        result = Runner.run_streamed(
            nutrition_agent,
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

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                async with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments

        await msg.update()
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
