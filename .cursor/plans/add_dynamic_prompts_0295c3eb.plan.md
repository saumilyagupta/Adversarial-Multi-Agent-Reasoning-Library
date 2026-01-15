---
name: Add Dynamic Prompts
overview: Add a dynamic prompt feature to the Agent class that allows appending runtime-populated prompt templates to the base prompt, using placeholder substitution.
todos:
  - id: update-agent-class
    content: Add dynamic_prompt and dynamic_prompt_template params to Agent class
    status: completed
  - id: update-build-messages
    content: Modify _build_messages() to append formatted dynamic prompt
    status: completed
  - id: update-ask-method
    content: Update ask() method to accept dynamic_prompt_vars parameter
    status: completed
  - id: update-inference
    content: Update infer() to pass dynamic_prompt_vars to agents
    status: completed
  - id: define-template-main
    content: Define JUDGE_PROMPT_TEMPLATE in main.py
    status: completed
---

# Add Dynamic Prompt Feature to Agents

## Overview

Modify the `Agent` class to support dynamic prompts that are appended to the base prompt at runtime, with placeholder variables that get filled in when the agent is called.

## Key Files to Modify

1. **[src/core/agent.py](src/core/agent.py)** - Add `dynamic_prompt` and `dynamic_prompt_template` parameters
2. **[src/core/inference.py](src/core/inference.py)** - Pass dynamic prompt variables through `infer()`
3. **[main.py](main.py)** - Define `JUDGE_PROMPT_TEMPLATE` and update agent definitions

## Implementation Details

### 1. Update Agent Class

Add new parameters to `Agent.__init__()`:

- `dynamic_prompt: bool = False` - Enable/disable dynamic prompts
- `dynamic_prompt_template: Optional[str] = None `- Template with `{placeholder}` syntax

Add methods:

- `set_dynamic_prompt(template: str)` - Update the template at runtime
- `format_dynamic_prompt(**kwargs)` - Format template with provided variables

Modify `_build_messages()` to append the formatted dynamic prompt when enabled.

### 2. Update Inference Function

Modify `infer()` to accept and pass `dynamic_prompt_vars: dict` to each agent's `ask()` method.

### 3. Usage Example

```python
JUDGE_PROMPT_TEMPLATE = """
## Current Context
Arguments from agents: {arguments_summary}
Total critiques: {critique_count}
"""

JUDGE = Agent(
    prompt=JUDGE_PROMPT,
    llm_params=LLM_PARAMS,
    agenttype='judge',
    name="judge",
    dynamic_prompt=True,
    dynamic_prompt_template=JUDGE_PROMPT_TEMPLATE
)

# At runtime, pass variables:
result = JUDGE.ask(query, dynamic_prompt_vars={
    "arguments_summary": "...",
    "critique_count": 5
})
```

## Data Flow

```mermaid
flowchart TD
    A[Agent.ask] --> B{dynamic_prompt enabled?}
    B -->|No| C[Use base prompt only]
    B -->|Yes| D[Format dynamic_prompt_template with kwargs]
    D --> E[Append to base prompt]
    E --> F[Build messages with combined prompt]
    C --> F
    F --> G[Call LLM]






```