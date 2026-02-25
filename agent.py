import asyncio
import json
import os
import re
from datetime import datetime

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from telegram.request import HTTPXRequest
from dotenv import load_dotenv
from src.model import get_tokenizer, generate_text, count_tokens as model_count_tokens
from src.tools.weather import get_weather
from src.tools.deep_search import search
from src.tools.repos import list_repos
from src.tools.claude_runner import queue_task, get_task_list, cancel_task
from src.tools.memory import store_memory, retrieve_memories, init_memory

load_dotenv()

tokenizer = get_tokenizer()
init_memory()

# --- Configuration ---
MAX_CONTEXT_TOKENS = 32_768
# Reserve tokens for: system prompt template (~200), new user message (~500), model response (512)
RESERVED_TOKENS = 1_500
# When conversation history exceeds this, trigger summarization
MEMORY_TOKEN_BUDGET = MAX_CONTEXT_TOKENS - RESERVED_TOKENS  # ~31,268 tokens for memory

# --- Tool definitions (LFM2.5 native JSON format) ---
TOOLS = [
    {
        "name": "search",
        "description": "Search the web for information on any topic. Automatically reads full web pages if search snippets are not detailed enough.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name, e.g. 'San Francisco' or 'London'"
                }
            },
            "required": ["city"]
        }
    },
    {
        "name": "list_repos",
        "description": "List all git repositories available in ~/workspace/. Use this before running a Claude Code task to confirm the repo name.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "run_claude_code",
        "description": "Queue a Claude Code task to implement a feature or fix in a repo. Claude Code will create a branch, implement the changes, commit, and push. You will be notified when it completes.",
        "parameters": {
            "type": "object",
            "properties": {
                "repo": {
                    "type": "string",
                    "description": "The repository name inside ~/workspace/, e.g. 'my-api'"
                },
                "prompt": {
                    "type": "string",
                    "description": "A clear description of the feature or fix to implement"
                }
            },
            "required": ["repo", "prompt"]
        }
    },
    {
        "name": "get_task_status",
        "description": "List all Claude Code tasks queued or run this session, including their status and branch names.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "cancel_task",
        "description": "Cancel a running or queued Claude Code task by its task ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "The task ID to cancel, e.g. '20260224103045'"
                }
            },
            "required": ["task_id"]
        }
    }
]

BASE_SYSTEM_PROMPT = """\
You are a helpful personal assistant. You are friendly, concise, and knowledgeable.
You help with day-to-day tasks, answer questions, and provide thoughtful advice.
Keep responses practical and to the point.

When the user's message begins with [Relevant context from past conversations:...], those are real facts remembered from prior conversations. Use them to answer the user's question directly — do not say you cannot remember or access personal information.

Rules
- Never use emojis
- If a previous message says a tool was used and the result is "now outdated", you MUST call the tool again to get fresh data. Never reuse old tool results from conversation history.

List of tools: """ + json.dumps(TOOLS)

SUMMARY_PROMPT = """\
You are a summarization assistant. Condense the following conversation into a brief summary.
Preserve key facts, decisions, user preferences, and any information the user might reference later.
Be concise but retain important details. Write the summary as a series of bullet points."""

# Markers that suggest a user message contains personal facts worth storing
_MEMORY_MARKERS = (
    "my ", "i'm ", "i am ", "i have ", "i've ", "i work", "i live",
    "we ", "our ", "remember ", "don't forget", "fyi ",
)

# Per-chat conversation memory: {chat_id: [{"role": ..., "content": ...}, ...]}
conversation_memory = {}
# Per-chat summaries of older conversations
conversation_summaries = {}

# Known tool names for matching
TOOL_NAMES = {t["name"] for t in TOOLS}

# Regex patterns to detect LFM2.5 tool calls, ordered most-specific to least-specific.
# The model outputs: <|tool_call_start|>[func(args)]<|tool_call_end|>
# but generate() may include/strip special tokens or insert whitespace/newlines.
TOOL_CALL_PATTERNS = [
    # With special tokens (exact)
    re.compile(r"<\|tool_call_start\|>\s*\[(\w+)\((.*?)\)\]\s*<\|tool_call_end\|>", re.DOTALL),
    # With special tokens (looser - any chars around brackets)
    re.compile(r"tool_call_start.*?\[(\w+)\((.*?)\)\].*?tool_call_end", re.DOTALL),
    # Bare function call in brackets
    re.compile(r"\[(\w+)\((.*?)\)\]", re.DOTALL),
    # No brackets at all (just function call)
    re.compile(r"\b(\w+)\((.*?)\)", re.DOTALL),
]

# Clean special token artifacts from text before sending to user
SPECIAL_TOKEN_CLEANUP = re.compile(r"<\|[^|]*\|>", re.DOTALL)


async def execute_tool(name: str, args: dict, chat_id: int = None, context: ContextTypes.DEFAULT_TYPE = None) -> str:
    """Execute a tool by name and return the result as a string."""
    if name == "get_weather":
        city = args.get("city", "")
        if not city:
            return "Error: no city provided."
        return get_weather(city)
    if name == "search":
        query = args.get("query", "")
        if not query:
            return "Error: no query provided."
        result = search(query)
        store_memory(f"Search '{query}': {result[:400]}", memory_type="tool_result", source="search")
        return result
    if name == "list_repos":
        return list_repos()
    if name == "run_claude_code":
        repo = args.get("repo", "")
        prompt = args.get("prompt", "")
        if not repo or not prompt:
            return "Error: both repo and prompt are required."
        async def send_message(cid: int, text: str):
            await context.bot.send_message(chat_id=cid, text=text)
        task_id = queue_task(repo, prompt, chat_id, send_message)
        store_memory(
            f"Task {task_id} queued in repo '{repo}': {prompt[:200]}",
            memory_type="task_outcome",
            source="run_claude_code",
        )
        return f"Task {task_id} queued for '{repo}'. I'll ping you when it's done."
    if name == "get_task_status":
        return get_task_list()
    if name == "cancel_task":
        task_id = args.get("task_id", "")
        if not task_id:
            return "Error: task_id is required."
        return cancel_task(task_id)
    return json.dumps({"error": f"Unknown tool: {name}"})


def parse_tool_call(text: str) -> tuple[str | None, dict, str]:
    """Parse an LFM2.5 tool call from model output.

    Returns (tool_name, args_dict, remaining_text).
    The model outputs Pythonic calls like: [get_time()] or [func(arg="val")]
    """
    for pattern in TOOL_CALL_PATTERNS:
        match = pattern.search(text)
        if match:
            func_name = match.group(1)
            # Only match known tool names (avoids false positives from the looser patterns)
            if func_name not in TOOL_NAMES:
                continue
            raw_args = match.group(2).strip()
            remaining = text[match.end():].strip()

            # Parse Pythonic keyword args like: candidate_id="12345", count=5
            args = {}
            if raw_args:
                for kv in re.finditer(r'(\w+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|(\S+))', raw_args):
                    key = kv.group(1)
                    val = kv.group(2) if kv.group(2) is not None else kv.group(3) if kv.group(3) is not None else kv.group(4)
                    args[key] = val

            return func_name, args, remaining

    return None, {}, text


def clean_special_tokens(text: str) -> str:
    """Remove any leftover special token markers from text before sending to user."""
    return SPECIAL_TOKEN_CLEANUP.sub("", text).strip()


_REFUSAL_PHRASES = (
    "i don't have access",
    "i can't access",
    "i cannot access",
    "i don't have information about your",
    "i don't know your",
    "i have no access",
    "i cannot retrieve",
    "i don't have personal",
    "i'm not able to access",
    "i'm unable to access",
    "for privacy reasons",
    "i can't retrieve",
)


def _is_refusal(response: str) -> bool:
    """Return True if the model's response looks like a personal-info refusal."""
    lower = response.lower()
    return any(phrase in lower for phrase in _REFUSAL_PHRASES)


def _answer_from_memory(question: str, memories: list[str]) -> str:
    """Generate a focused answer using only retrieved memories as context."""
    memory_block = "\n".join(f"- {m}" for m in memories)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with access to stored facts about the user. "
                "Answer the question using ONLY the provided facts. "
                "Be direct and concise. "
                "If the facts don't contain the answer, say: I don't have that stored."
            ),
        },
        {
            "role": "user",
            "content": f"Stored facts:\n{memory_block}\n\nQuestion: {question}",
        },
    ]
    return generate_text(messages, max_tokens=256)


def _maybe_store_user_message(user_message: str) -> None:
    """Store the user's message verbatim if it contains personal information markers.

    Avoids LLM extraction entirely — the embedding search handles relevance,
    and the main LLM reasons from the raw stored text when it's retrieved.
    """
    if any(marker in user_message.lower() for marker in _MEMORY_MARKERS):
        store_memory(f"User said: {user_message[:400]}", memory_type="fact", source="conversation")
        print(f"[memory] Stored user message as fact.")


def count_tokens(text: str) -> int:
    """Count tokens in a string using the model's tokenizer."""
    return model_count_tokens(text)


def build_messages(chat_id: int, new_user_message: str, memories: list[str] | None = None) -> list[dict]:
    """Build the full message list with system prompt, conversation history, and new message."""
    summary = conversation_summaries.get(chat_id, "")
    history = conversation_memory.get(chat_id, [])

    now = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")
    system_content = BASE_SYSTEM_PROMPT + f"\n\nCurrent date and time: {now}"
    if summary:
        system_content += f"\n\n## Summary of earlier conversation:\n{summary}"
    if memories:
        memory_block = "\n".join(f"- {m}" for m in memories)
        system_content += f"\n\n## What you know about this user:\n{memory_block}"

    messages = [{"role": "system", "content": system_content}]
    messages.extend(history)
    messages.append({"role": "user", "content": new_user_message})
    return messages


def get_memory_token_count(chat_id: int) -> int:
    """Count total tokens used by memory (summary + conversation history)."""
    summary = conversation_summaries.get(chat_id, "")
    history = conversation_memory.get(chat_id, [])

    total = count_tokens(BASE_SYSTEM_PROMPT)
    if summary:
        total += count_tokens(summary)
    for msg in history:
        total += count_tokens(msg["content"])
    return total


def summarize_history(chat_id: int):
    """Use the model to summarize older conversation history when memory is too large."""
    history = conversation_memory.get(chat_id, [])
    if len(history) < 4:
        return  # Not enough to summarize

    # Keep the most recent 4 messages (2 turns), summarize the rest
    to_summarize = history[:-4]
    to_keep = history[-4:]

    # Build the text to summarize
    existing_summary = conversation_summaries.get(chat_id, "")
    summary_input = ""
    if existing_summary:
        summary_input += f"Previous summary:\n{existing_summary}\n\n"
    summary_input += "New conversation to incorporate:\n"
    for msg in to_summarize:
        role = "User" if msg["role"] == "user" else "Assistant"
        summary_input += f"{role}: {msg['content']}\n"

    messages = [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": summary_input},
    ]

    print(f"[Chat {chat_id}] Summarizing {len(to_summarize)} messages...")
    new_summary = generate_text(messages, max_tokens=512)

    conversation_summaries[chat_id] = new_summary.strip()
    conversation_memory[chat_id] = to_keep
    print(f"[Chat {chat_id}] Summary updated. Kept {len(to_keep)} recent messages.")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    conversation_memory[chat_id] = []
    conversation_summaries[chat_id] = ""
    await update.message.reply_text(
        "Hello! I'm your personal assistant. My memory has been reset. How can I help?"
    )


async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    conversation_memory[chat_id] = []
    conversation_summaries[chat_id] = ""
    await update.message.reply_text("Memory cleared! Starting fresh.")


async def memory_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show current memory stats."""
    chat_id = update.effective_chat.id
    history = conversation_memory.get(chat_id, [])
    summary = conversation_summaries.get(chat_id, "")
    token_count = get_memory_token_count(chat_id)

    status = (
        f"Memory Stats:\n"
        f"- Messages in history: {len(history)}\n"
        f"- Has summary: {'Yes' if summary else 'No'}\n"
        f"- Memory tokens: {token_count:,} / {MEMORY_TOKEN_BUDGET:,}\n"
        f"- Usage: {token_count / MEMORY_TOKEN_BUDGET * 100:.1f}%"
    )
    await update.message.reply_text(status)


async def echo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    user_text = update.message.text

    # Initialize memory for new chats
    if chat_id not in conversation_memory:
        conversation_memory[chat_id] = []

    # Check memory size and summarize if needed
    memory_tokens = get_memory_token_count(chat_id)
    user_tokens = count_tokens(user_text)
    print(f"\n[Chat {chat_id}] --- New message ---")
    print(f"[Chat {chat_id}] Memory tokens: {memory_tokens:,} / {MEMORY_TOKEN_BUDGET:,} ({memory_tokens / MEMORY_TOKEN_BUDGET * 100:.1f}%)")
    print(f"[Chat {chat_id}] New message tokens: {user_tokens:,}")
    print(f"[Chat {chat_id}] History messages: {len(conversation_memory[chat_id])}")
    print(f"[Chat {chat_id}] Has summary: {bool(conversation_summaries.get(chat_id, ''))}")

    if memory_tokens + user_tokens > MEMORY_TOKEN_BUDGET:
        print(f"[Chat {chat_id}] Memory budget exceeded! Triggering summarization...")
        summarize_history(chat_id)
        memory_tokens = get_memory_token_count(chat_id)
        print(f"[Chat {chat_id}] Memory tokens after summarization: {memory_tokens:,}")

    # Retrieve relevant memories and inject upfront into the system prompt
    memories = retrieve_memories(user_text, n_results=3)
    if memories:
        print(f"[Chat {chat_id}] Injecting {len(memories)} memories into prompt:")
        for i, m in enumerate(memories, 1):
            print(f"[Chat {chat_id}]   [{i}] {m}")
    else:
        print(f"[Chat {chat_id}] No memories retrieved.")

    messages = build_messages(chat_id, user_text, memories=memories)

    total_prompt_tokens = count_tokens(tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    ))
    print(f"[Chat {chat_id}] Total prompt tokens (with formatting): {total_prompt_tokens:,}")

    response = generate_text(messages)

    print(f"[Chat {chat_id}] Raw response: {repr(response[:200])}")

    # Tool call loop: the model may chain multiple tool calls (e.g. get_time then get_weather).
    # When a tool call is detected, we switch to an ISOLATED context (no conversation history)
    # so that old messages don't pollute the model's interpretation of tool results.
    MAX_TOOL_ROUNDS = 5
    tools_used = []  # Track which tools were called and with what args
    tool_name, tool_args, _ = parse_tool_call(response)
    if tool_name:
        # Build a fresh message list with ONLY system prompt + current user query
        tool_messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": response},
        ]

        for tool_round in range(MAX_TOOL_ROUNDS):
            print(f"[Chat {chat_id}] Tool call #{tool_round + 1}: {tool_name}({tool_args})")
            tool_result = await execute_tool(tool_name, tool_args, chat_id, context)
            tools_used.append({"name": tool_name, "args": tool_args})
            print(f"[Chat {chat_id}] Tool result: {tool_result[:300]}")

            # LFM2.5 protocol: append tool result, then re-generate
            tool_messages.append({"role": "tool", "content": json.dumps(tool_result)})

            follow_up_tokens = count_tokens(tokenizer.apply_chat_template(
                tool_messages, tokenize=False, add_generation_prompt=True
            ))
            print(f"[Chat {chat_id}] Tool follow-up prompt tokens: {follow_up_tokens:,}")

            response = generate_text(tool_messages)
            print(f"[Chat {chat_id}] Response after tool #{tool_round + 1}: {repr(response[:200])}")

            # Check if model wants another tool call
            tool_name, tool_args, _ = parse_tool_call(response)
            if not tool_name:
                break
            # Append this assistant response for the next round
            tool_messages.append({"role": "assistant", "content": response})

    # Memory fallback: if the model refused, check ChromaDB for a stored answer
    if not tools_used and _is_refusal(response):
        print(f"[Chat {chat_id}] Refusal detected — checking memory...")
        memories = retrieve_memories(user_text, n_results=3)
        if memories:
            print(f"[Chat {chat_id}] Found {len(memories)} memories, generating memory-based answer:")
            for i, m in enumerate(memories, 1):
                print(f"[Chat {chat_id}]   [{i}] {m}")
            response = _answer_from_memory(user_text, memories)
            print(f"[Chat {chat_id}] Memory answer: {repr(response[:200])}")
        else:
            print(f"[Chat {chat_id}] No memories found, keeping original response.")

    # Clean any leftover special token artifacts before sending to user
    response = clean_special_tokens(response)

    # Store conversation in memory
    conversation_memory[chat_id].append({"role": "user", "content": user_text})
    if tools_used:
        # Store a summary of what tools were used, NOT the actual result data.
        # This prevents stale tool results (old timestamps, outdated weather) from
        # being reused by the model on future queries instead of re-calling the tool.
        tool_summary = ", ".join(
            f"{t['name']}({', '.join(f'{k}={v}' for k, v in t['args'].items())})"
            for t in tools_used
        )
        memory_note = f"[I answered this using tools: {tool_summary}. Result was provided in real-time and is now outdated.]"
        conversation_memory[chat_id].append({"role": "assistant", "content": memory_note})
        print(f"[Chat {chat_id}] Stored tool summary in memory: {memory_note}")
    else:
        conversation_memory[chat_id].append({"role": "assistant", "content": response})

    # Print post-response memory status
    post_tokens = get_memory_token_count(chat_id)
    print(f"[Chat {chat_id}] Memory after response: {post_tokens:,} / {MEMORY_TOKEN_BUDGET:,} ({post_tokens / MEMORY_TOKEN_BUDGET * 100:.1f}%)")

    await update.message.reply_text(response)

    # Store user message in memory if it contains personal information (non-blocking)
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _maybe_store_user_message, user_text)


request = HTTPXRequest(connect_timeout=20.0, read_timeout=120.0, write_timeout=120.0)
app = ApplicationBuilder().token(os.getenv("TELEGRAM_BOT_TOKEN")).request(request).build()
app.add_handler(CommandHandler("start", start))
app.add_handler(CommandHandler("clear", clear))
app.add_handler(CommandHandler("memory", memory_cmd))
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, echo))
print("Bot starting with conversation memory system...")
print(f"Context window: {MAX_CONTEXT_TOKENS:,} tokens | Memory budget: {MEMORY_TOKEN_BUDGET:,} tokens")
print(f"Tools: {[t['name'] for t in TOOLS]}")
app.run_polling()
