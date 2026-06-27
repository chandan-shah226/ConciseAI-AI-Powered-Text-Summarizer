# Use a lightweight Python base image
FROM python:3.10-slim

# Set environment variables
# - PYTHONUNBUFFERED: Prevents Python from buffering stdout/stderr
# - PYTHONDONTWRITEBYTECODE: Prevents Python from writing .pyc files
# - HF_HOME: Specifies the cache location for Hugging Face Hub (writeable by non-root user)
# - PORT: Dynamic port configuration, defaults to 7860 for Hugging Face Spaces
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/tmp/hf_home \
    PORT=7860

# Set working directory inside container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user (UID 1000) for security and Hugging Face compatibility
RUN groupadd -g 1000 appuser && \
    useradd -u 1000 -g appuser -m -s /bin/bash appuser

# Prepare cache directories and set correct ownership
RUN mkdir -p /tmp/hf_home && chown -R appuser:appuser /tmp/hf_home /app

# Switch to non-root user context
USER appuser

# Set PATH to include local user pip binaries
ENV PATH=/home/appuser/.local/bin:$PATH

# Copy dependencies list
COPY --chown=appuser:appuser requirements.txt .

# Install dependencies
# We install torch with the CPU index URL to keep the container lightweight, 
# then install remaining packages from requirements.txt.
RUN pip install --no-cache-dir --user --upgrade pip && \
    pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --user -r requirements.txt

# Copy application files (app.py, templates/, saved_summary_model/)
COPY --chown=appuser:appuser . .

# Expose port (HF Spaces routes traffic here)
EXPOSE 7860

# Run FastAPI app with Uvicorn, binding to 0.0.0.0 and dynamically using $PORT
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
