FROM python:3.11-slim

WORKDIR /app

# Install uv for fast dependency resolution
RUN pip install uv --no-cache-dir

# Copy dependency files first for layer caching
COPY pyproject.toml ./

# Install all dependencies
RUN uv pip install --system --no-cache ".[dev]"

# Copy source code
COPY . .

# Expose FastAPI port
EXPOSE 8000

# Run ingest then start server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
