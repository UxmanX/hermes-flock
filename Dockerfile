# Glama MCP inspection & portable container runtime for hermes-flock-mcp.
# Serves all 12 hermes-flock MCP tools over stdio (and supports --transport streamable-http).
# Includes git for isolated worktree code races and deterministic zero-API mock runs.
FROM python:3.12-slim

WORKDIR /app

# Install git for isolated git-worktree code races and clean diff/merge verification
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir ".[mcp]"

RUN useradd -m appuser
USER appuser

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["hermes-flock-mcp"]
