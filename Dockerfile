# ==============================================================================
# Dockerfile for Underwater Acoustic Classification
# Supports: Ensemble, CNN, LightGBM, XGBoost, YAMNet
# ==============================================================================

# Use Python 3.10 as base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies for audio processing
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    libgomp1 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all model directories and files
COPY inference.py .
COPY cnn/ ./cnn/
COPY lightgbm/ ./lightgbm/
COPY xgboost/ ./xgboost/
COPY oceanclassifieryamnet/ ./oceanclassifieryamnet/

# Create directories for input/output
RUN mkdir -p /data /output

# Set environment variables
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV PYTHONUNBUFFERED=1

# Default: Run ensemble model on /data folder
ENTRYPOINT ["python", "inference.py"]
CMD ["--input", "/data", "--output", "/output/submission_results.json", "--model", "ensemble"]
