# 1. Start from an official, lightweight Python 3.11 image
FROM python:3.11-slim

# 2. Prevent Python from buffering logs (so print/errors show up immediately)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Set the working directory inside the container
WORKDIR /app

# 4. Copy ONLY requirements first so Docker caches the slow pip install layer
COPY requirements.serve.txt .

# 5. Install CPU-only PyTorch first, then the lightweight serving deps
RUN pip install --no-cache-dir --default-timeout=300 torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --default-timeout=300 -r requirements.serve.txt

# 6. Copy only the files needed for serving (not data/raw or notebooks)
COPY app.py .
COPY configs/model_config.yaml configs/model_config.yaml
COPY src/models/mmoe.py src/models/mmoe.py
COPY artifacts/mmoe_best.pt artifacts/mmoe_best.pt
COPY artifacts/scaler_stats.json artifacts/scaler_stats.json

# 7. Document the port Uvicorn listens on
EXPOSE 8000

# 8. Command that runs when the container starts
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]