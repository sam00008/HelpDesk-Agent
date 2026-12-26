# Helpdesk Agent: workflow automation with RAG

One LangGraph agent that answers IT/HR questions from documents and raises tickets through an MCP tool.

## Architecture
```mermaid
flowchart LR
  Q[User request] --> R{Route}
  R -->|question| A[Retrieve from Chroma]
  R -->|problem or ticket| T[Ticket wrapper]
  A -->|score >= 0.2| S[LLM answer with source]
  A -->|score < 0.2| E[Refer to helpdesk]
  T --> M[MCP server]
```

## Run (Python 3.10+)
    pip install -r requirements.txt
    export TICKET_TOKEN=dev-secret    # Windows PowerShell: $env:TICKET_TOKEN="dev-secret"
    python -m app.agent "How do I reset my password?"
    python -m app.agent "My laptop is broken"
    python -m pytest -q

## Adding the LLM
Free and local: install Ollama, then

    ollama pull llama3.2
    export LLM_PROVIDER=ollama          # PowerShell: $env:LLM_PROVIDER="ollama"

Or use the Claude API (paid):

    export LLM_PROVIDER=anthropic
    export ANTHROPIC_API_KEY=your-key   # never commit this

`LLM_MODEL` overrides the default model. Without `LLM_PROVIDER`, or if the call fails, the retrieved passage is returned.
Tests use a fake model, so they need no key and do not measure real answer quality.

## Files
| File | Purpose |
|---|---|
| app/agent.py | Graph nodes and routing |
| app/llm.py | Ollama and Claude providers, grounding prompt |
| app/rag.py | Chunking, embedding, retrieval |
| app/tools.py | Auth, timeout, retry, failure handling |
| app/mcp_server.py | Mock ticket tool |
| tests/golden.json | Expected behaviour for sample requests |
| .github/workflows/test.yml | Runs tests in CI |

## Design decisions
- **RAG, not prompt or ontology:** policy text changes often and answers should cite a source.
- **Code, not retrieval, for routing:** a regex is predictable and testable.
- **Idempotency:** retries reuse one request ID. Only timeouts and connection errors are retried.

## Debugging a failed case
Check the route (agent), then the retrieved source and score (data or embedding), then the tool error.

## Limitations and next steps
- LLM answers can still be wrong. Check them against the cited source; there is no automated evaluation of them yet.
- Embeddings match words, not meaning. Compare them with a sentence-embedding model.
- Regex routing misses many phrasings.
- Tickets are mocked and held in memory; each call starts a new server, so nothing persists. The shared token is demo-level auth, not OAuth.
- Only three small documents and five golden cases, so passing tests do not show real-world accuracy.
# HelpDesk-Agent
