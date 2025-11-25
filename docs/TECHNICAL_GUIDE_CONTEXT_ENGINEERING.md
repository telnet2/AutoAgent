# Technical Guide: Context Engineering in AutoAgent

## Overview

Context engineering is the discipline of managing the information passed to Large Language Models within their limited context windows. This guide covers AutoAgent's comprehensive approach to context management, including message history, state variables, truncation strategies, and memory systems.

---

## 1. Context Window Architecture

### 1.1 Context Budget Allocation

```
Total Context Window (e.g., 128K tokens)
├── System Prompt (5-15%)
│   └── Dynamic instructions, capabilities, constraints
├── Few-Shot Examples (10-20%)
│   └── Task-specific demonstrations
├── Conversation History (50-70%)
│   └── User messages, assistant responses, tool calls/results
├── Tool Schemas (5-10%)
│   └── JSON schemas for available tools
└── Response Buffer (10-15%)
    └── Reserved for model generation
```

### 1.2 Message Array Structure

```python
messages = [
    # Layer 1: System Prompt
    {"role": "system", "content": "<dynamic instructions>"},

    # Layer 2: Few-Shot Examples (optional)
    {"role": "user", "content": "<example query>"},
    {"role": "assistant", "content": "...", "tool_calls": [...]},
    {"role": "tool", "content": "...", "tool_call_id": "..."},

    # Layer 3: Actual Conversation History
    {"role": "user", "content": "<user message 1>"},
    {"role": "assistant", "content": "...", "tool_calls": [...]},
    {"role": "tool", "content": "...", "tool_call_id": "..."},

    # Layer 4: Current Query
    {"role": "user", "content": "<current user query>"}
]
```

---

## 2. Context Variables System

### 2.1 Core Implementation

```python
# From: autoagent/core.py

__CTX_VARS_NAME__ = "context_variables"

def get_chat_completion(self, agent, history, context_variables, ...):
    # Convert to defaultdict for safe access
    context_variables = defaultdict(str, context_variables)

    # Generate dynamic instructions
    instructions = (
        agent.instructions(context_variables)
        if callable(agent.instructions)
        else agent.instructions
    )

    # Generate dynamic examples
    if agent.examples:
        examples = (
            agent.examples(context_variables)
            if callable(agent.examples)
            else agent.examples
        )
        history = examples + history

    # Build final message array
    messages = [{"role": "system", "content": instructions}] + history
```

### 2.2 Standard Context Variables

```python
# Typical context_variables structure
context_variables = {
    # Execution environments
    "code_env": DockerEnv(...),      # Code execution environment
    "web_env": BrowserEnv(...),      # Web browsing environment
    "file_env": LocalEnv(...),       # File system access

    # Session state
    "working_dir": "workplace",       # Current working directory
    "task_description": "...",        # Original task
    "session_id": "abc123",           # Unique session identifier

    # User context
    "user_name": "developer",
    "user_preferences": {...},

    # Accumulated state
    "created_files": [],              # Files created this session
    "executed_commands": [],          # Commands run this session
    "errors_encountered": [],         # Errors for debugging
}
```

### 2.3 Context Variable Updates

```python
# Tool can update context variables
class Result(BaseModel):
    value: str = ""
    agent: Optional[Agent] = None
    context_variables: dict = {}      # Updates to merge
    image: Optional[str] = None

# Example: Tool updating context
@register_tool("create_file")
def create_file(path: str, content: str, context_variables) -> Result:
    # ... create file logic ...

    # Return with context update
    return Result(
        value=f"File created at {path}",
        context_variables={
            "created_files": context_variables.get("created_files", []) + [path]
        }
    )
```

### 2.4 Context Variable Injection

```python
# From: autoagent/core.py

def handle_tool_calls(self, tool_calls, functions, context_variables, debug):
    for tool_call in tool_calls:
        func = function_map[name]
        args = json.loads(tool_call.function.arguments)

        # Inject context_variables if function accepts it
        if "context_variables" in inspect.signature(func).parameters.keys():
            args["context_variables"] = context_variables

        # Execute tool with injected context
        raw_result = func(**args)
        result = self.handle_function_result(raw_result, debug)

        # Merge any context updates from the result
        partial_response.context_variables.update(result.context_variables)
```

---

## 3. Token Management

### 3.1 Token Counting

```python
# From: autoagent/registry.py

import tiktoken

def encode_string_by_tiktoken(content: str, model_name: str = "gpt-4o"):
    """Encode string to tokens using tiktoken."""
    ENCODER = tiktoken.encoding_for_model(model_name)
    tokens = ENCODER.encode(content)
    return tokens

def decode_tokens_by_tiktoken(tokens: list[int], model_name: str = "gpt-4o"):
    """Decode tokens back to string."""
    ENCODER = tiktoken.encoding_for_model(model_name)
    content = ENCODER.decode(tokens)
    return content

def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count tokens in text."""
    return len(encode_string_by_tiktoken(text, model))
```

### 3.2 Output Truncation

```python
MAX_OUTPUT_LENGTH = 12000  # tokens

def truncate_output(output: str, max_length: int = MAX_OUTPUT_LENGTH) -> str:
    """Truncate output if it exceeds max_length tokens."""
    tokens = encode_string_by_tiktoken(output)

    if len(tokens) > max_length:
        truncated = decode_tokens_by_tiktoken(tokens[:max_length])
        return (
            truncated +
            f"\n\n[TOOL WARNING] Output truncated, exceeded {max_length} tokens)\n"
            "[TOOL SUGGESTION] Consider saving output to a file instead."
        )

    return output
```

### 3.3 Plugin Tool Auto-Truncation

```python
# From: autoagent/registry.py

def register(self, type, name=None, func_name=None):
    def decorator(func):
        if type == "plugin_tool":
            original_func = func

            @functools.wraps(original_func)
            def wrapped_func(*args, **kwargs):
                result = original_func(*args, **kwargs)
                if isinstance(result, str):
                    return truncate_output(result)  # Auto-truncate
                return result

            # Register wrapped version
            self._registry["plugin_tools"][func_name] = wrapped_func
        else:
            self._registry[f"{type}s"][func_name] = func

        return func
    return decorator
```

---

## 4. Viewport Pagination System

### 4.1 Architecture

For handling large outputs (terminal, files, web pages), AutoAgent implements a viewport system:

```
Full Content (potentially 100K+ tokens)
┌────────────────────────────────────────┐
│ Page 1: Lines 1-100                    │
├────────────────────────────────────────┤
│ Page 2: Lines 101-200                  │
├────────────────────────────────────────┤
│ Page 3: Lines 201-300  ◄── Current     │
├────────────────────────────────────────┤
│ Page 4: Lines 301-400                  │
├────────────────────────────────────────┤
│ ...                                    │
└────────────────────────────────────────┘

Only current viewport is sent to LLM
```

### 4.2 Terminal Viewport Implementation

```python
# From: autoagent/tools/terminal_tools.py

terminal_env = RequestsMarkdownBrowser(
    local_root=os.getcwd(),
    workplace_name="terminal_env",
    viewport_size=1024 * 8  # 8KB per page
)

def _get_browser_state(env: RequestsMarkdownBrowser) -> Tuple[str, str]:
    """Get current viewport state with metadata."""
    current_page = env.viewport_current_page
    total_pages = len(env.viewport_pages)

    header = f"Terminal viewport position: Showing page {current_page+1} of {total_pages}.\n"

    if total_pages > 1:
        header += (
            "[NOTE] Use `terminal_page_up` to scroll up, "
            "`terminal_page_down` to scroll down, or "
            "`terminal_page_to` to jump to a specific page.\n"
        )

    return (header, env.viewport)
```

### 4.3 Navigation Tools

```python
@register_tool("terminal_page_up")
def terminal_page_up():
    """Scroll the viewport UP one page-length."""
    terminal_env.page_up()
    header, content = _get_browser_state(terminal_env)
    return header + "\n" + "=" * 50 + "\n" + content

@register_tool("terminal_page_down")
def terminal_page_down():
    """Scroll the viewport DOWN one page-length."""
    terminal_env.page_down()
    header, content = _get_browser_state(terminal_env)
    return header + "\n" + "=" * 50 + "\n" + content

@register_tool("terminal_page_to")
def terminal_page_to(page_idx: int):
    """Move viewport to specific page (1-indexed)."""
    terminal_env.page_to(page_idx - 1)
    header, content = _get_browser_state(terminal_env)
    return header + "\n" + "=" * 50 + "\n" + content
```

### 4.4 Terminal Output Processing

```python
def process_terminal_response(func):
    """Decorator that saves output to file for viewport access."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)

        if isinstance(result, dict) and 'status' in result:
            res_output = result['result'] or " "

            # Add status prefix
            if result['status'] != 0:
                res_output = f"[ERROR] {res_output}"
            else:
                res_output = f"[SUCCESS] {res_output}"

            # Save to temp file
            tmp_file = os.path.join(
                os.getcwd(),
                "terminal_tmp",
                f"terminal_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}___{func.__name__}.txt"
            )
            Path(tmp_file).parent.mkdir(parents=True, exist_ok=True)
            with open(tmp_file, "w") as f:
                f.write(res_output)

            # Return viewport view
            return open_local_terminal_output(tmp_file)

        return result
    return wrapper
```

---

## 5. History Management

### 5.1 Message History Accumulation

```python
# From: autoagent/core.py

def run(self, agent, messages, context_variables={}, max_turns=float("inf"), ...):
    history = copy.deepcopy(messages)
    init_len = len(messages)

    while len(history) - init_len < max_turns and active_agent:
        # Get completion
        completion = self.get_chat_completion(
            agent=active_agent,
            history=history,  # Full history passed
            context_variables=context_variables,
            ...
        )

        # Add assistant message to history
        message = completion.choices[0].message
        history.append(json.loads(message.model_dump_json()))

        # Execute tools and add results to history
        if message.tool_calls:
            partial_response = self.handle_tool_calls(...)
            history.extend(partial_response.messages)

    return Response(
        messages=history[init_len:],  # Return only new messages
        agent=active_agent,
        context_variables=context_variables,
    )
```

### 5.2 History Pruning Strategies

```python
def prune_history(history: list, max_tokens: int, preserve_last_n: int = 5):
    """Prune history while preserving recent messages."""
    total_tokens = sum(count_tokens(str(m)) for m in history)

    if total_tokens <= max_tokens:
        return history

    # Always preserve first (system) and last N messages
    protected_start = history[:1]
    protected_end = history[-preserve_last_n:]
    middle = history[1:-preserve_last_n]

    # Remove oldest middle messages until under budget
    while middle and total_tokens > max_tokens:
        removed = middle.pop(0)
        total_tokens -= count_tokens(str(removed))

    return protected_start + middle + protected_end
```

### 5.3 Summarization Strategy

```python
def summarize_old_history(history: list, summarization_agent: Agent):
    """Summarize old messages to compress history."""
    if len(history) < 10:
        return history

    # Keep recent messages verbatim
    recent = history[-5:]
    old = history[:-5]

    # Summarize old messages
    summary_prompt = f"""Summarize the following conversation history concisely,
preserving key information about:
- User's original request
- Actions taken
- Important results
- Current state

History to summarize:
{json.dumps(old, indent=2)}
"""

    summary_response = summarization_agent.run(summary_prompt)

    # Return system message + summary + recent
    return [
        history[0],  # System message
        {"role": "system", "content": f"[Previous conversation summary]\n{summary_response}"},
        *recent
    ]
```

---

## 6. Model-Specific Context Handling

### 6.1 Sender Field Handling

```python
# From: autoagent/core.py

NOT_SUPPORT_SENDER = ["mistral", "groq"]

def prepare_messages_for_model(messages: list, model: str) -> list:
    """Remove unsupported fields for specific models."""
    messages = copy.deepcopy(messages)

    # Check if model supports sender field
    no_sender = any(ns in model.lower() for ns in NOT_SUPPORT_SENDER)

    if no_sender:
        for message in messages:
            if 'sender' in message:
                del message['sender']

    return messages
```

### 6.2 User Message Interleaving

```python
# From: autoagent/fn_call_converter.py

MUST_ADD_USER = ["deepseek-reasoner", "o1-mini", "deepseek-r1"]

def interleave_user_into_messages(messages: list[dict]) -> list[dict]:
    """Insert user messages between consecutive assistant messages."""
    new_messages = []

    for idx, message in enumerate(messages):
        # Insert user message between consecutive assistant messages
        if message["role"] == "assistant" and idx > 0 and messages[idx-1]["role"] == "assistant":
            new_messages.append({
                "role": "user",
                "content": "Please continue with the next action based on previous results."
            })
        new_messages.append(message.copy())

    # Ensure last message prompts action
    if new_messages and new_messages[-1]["role"] == "assistant":
        new_messages.append({
            "role": "user",
            "content": "Please proceed with the next step."
        })

    return new_messages
```

### 6.3 Gemini Tool Adaptation

```python
# From: autoagent/core.py

def adapt_tools_for_gemini(tools):
    """Ensure OBJECT parameters have properties for Gemini."""
    adapted_tools = []

    for tool in tools:
        adapted_tool = copy.deepcopy(tool)
        params = adapted_tool.get("function", {}).get("parameters", {})

        # Add dummy property if object has no properties
        if params.get("type") == "object":
            if "properties" not in params or not params["properties"]:
                params["properties"] = {
                    "placeholder": {
                        "type": "string",
                        "description": "Placeholder for Gemini compatibility"
                    }
                }

        adapted_tools.append(adapted_tool)

    return adapted_tools
```

---

## 7. Memory and Retrieval Systems

### 7.1 RAG Memory Architecture

```python
# From: autoagent/memory/rag_memory.py

class Memory:
    def __init__(
        self,
        project_path: str,
        db_name: str = '.sa',
        platform: str = 'OpenAI',
        embedding_model: str = "text-embedding-3-small"
    ):
        # ChromaDB for vector storage
        self.client = chromadb.PersistentClient(
            path=os.path.join(project_path, db_name)
        )
        self.collection_name = 'memory'

        # Embedding function
        if platform == 'OpenAI':
            self.embedder = lambda x: [
                i.embedding for i in
                openai_client.embeddings.create(input=x, model=embedding_model).data
            ]
        else:
            self.embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
```

### 7.2 Memory Operations

```python
def add_query(self, queries: List[Dict[str, str]], collection: str = None):
    """Add queries and responses to memory."""
    ids = [str(uuid.uuid4()) for _ in range(len(queries))]

    query_list = [q['query'] for q in queries]
    embeddings = self.embedder(query_list)
    added_time = datetime.now().isoformat()

    resp_list = [
        {'response': q['response'], 'created_at': added_time}
        for q in queries
    ]

    self.client.get_or_create_collection(collection or self.collection_name).add(
        documents=query_list,
        metadatas=resp_list,
        ids=ids,
        embeddings=embeddings
    )
    return ids

def query(self, query_texts: List[str], n_results: int = 5) -> QueryResult:
    """Retrieve relevant memories."""
    query_embedding = self.embedder(query_texts)
    return self.client.get_or_create_collection(self.collection_name).query(
        query_embeddings=query_embedding,
        n_results=n_results
    )
```

### 7.3 Integrating Memory with Context

```python
def enhance_context_with_memory(
    context_variables: dict,
    current_query: str,
    memory: Memory,
    n_results: int = 3
):
    """Augment context with relevant memories."""
    # Retrieve relevant past interactions
    results = memory.query([current_query], n_results=n_results)

    if results['documents'][0]:
        memory_context = "Relevant past interactions:\n"
        for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
            memory_context += f"- Query: {doc}\n  Response: {meta['response']}\n"

        context_variables['memory_context'] = memory_context

    return context_variables
```

---

## 8. Multimodal Context

### 8.1 Image Handling

```python
# From: autoagent/core.py

def handle_tool_calls(self, tool_calls, functions, context_variables, debug, handle_mm_func):
    for tool_call in tool_calls:
        result = self.handle_function_result(raw_result, debug)

        # Handle image results
        if result.image:
            assert handle_mm_func, "Multimodal handler required for image results"

            partial_response.messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": handle_mm_func(name, tool_call.function.arguments)
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{result.image}"
                        }
                    }
                ]
            })
```

### 8.2 Multimodal Handler Pattern

```python
def create_mm_handler(agent_name: str):
    """Create multimodal handler for an agent."""
    def handle_mm_func(tool_name: str, tool_args: str) -> str:
        return f"""After executing `{tool_name}({tool_args})`, the resulting image
is shown below. Please analyze the image and determine your next action
based on:
1. The current visual state
2. Previous actions and observations
3. The overall task objective
"""
    return handle_mm_func
```

---

## 9. Context Debugging

### 9.1 Context Inspector

```python
def inspect_context(context_variables: dict, history: list, agent: Agent):
    """Debug helper to analyze context state."""
    print("=" * 60)
    print("CONTEXT INSPECTION")
    print("=" * 60)

    # Context variables
    print("\n📦 Context Variables:")
    for key, value in context_variables.items():
        value_str = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
        print(f"  {key}: {value_str}")

    # History analysis
    print(f"\n📜 History: {len(history)} messages")
    role_counts = {}
    for msg in history:
        role = msg.get('role', 'unknown')
        role_counts[role] = role_counts.get(role, 0) + 1
    for role, count in role_counts.items():
        print(f"  {role}: {count}")

    # Token estimate
    history_tokens = sum(count_tokens(str(m)) for m in history)
    instructions = agent.instructions(context_variables) if callable(agent.instructions) else agent.instructions
    system_tokens = count_tokens(instructions)

    print(f"\n📊 Token Estimates:")
    print(f"  System prompt: {system_tokens}")
    print(f"  History: {history_tokens}")
    print(f"  Total: {system_tokens + history_tokens}")

    print("=" * 60)
```

### 9.2 Context Health Check

```python
def check_context_health(context_variables: dict, history: list, max_context: int = 100000):
    """Check for potential context issues."""
    issues = []

    # Check token budget
    total_tokens = sum(count_tokens(str(m)) for m in history)
    if total_tokens > max_context * 0.8:
        issues.append(f"WARNING: History using {total_tokens}/{max_context} tokens (>80%)")

    # Check for missing required context
    required_keys = ["code_env"]
    for key in required_keys:
        if key not in context_variables:
            issues.append(f"MISSING: Required context variable '{key}'")

    # Check for stale data
    if "session_start" in context_variables:
        session_age = time.time() - context_variables["session_start"]
        if session_age > 3600:  # 1 hour
            issues.append(f"STALE: Session is {session_age/60:.1f} minutes old")

    return issues
```

---

## 10. Best Practices Summary

### Context Variable Management
- Use `defaultdict(str, context_variables)` for safe access
- Hide internal variables from LLM
- Merge updates from tool results
- Keep context serializable

### Token Management
- Implement truncation with warnings
- Use viewport pagination for large outputs
- Monitor token usage per component
- Reserve buffer for model response

### History Management
- Preserve system prompt and recent messages
- Implement pruning strategies
- Consider summarization for long sessions
- Track message counts by role

### Multimodal Support
- Use base64 encoding for images
- Provide context with images
- Handle image results separately

### Debugging
- Implement context inspection tools
- Monitor token budgets
- Check for missing variables
- Log context state changes

---

*Document Version: 1.0*
*Technical Guide for AutoAgent Context Engineering*
