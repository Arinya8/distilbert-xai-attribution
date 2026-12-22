FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# warm the checkpoint into the image so the first visitor does not wait for a download
RUN python -c "from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification as M; \
DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased-finetuned-sst-2-english'); \
M.from_pretrained('distilbert-base-uncased-finetuned-sst-2-english')"

COPY . .

EXPOSE 7860
CMD ["gunicorn", "-b", "0.0.0.0:7860", "-w", "1", "--threads", "4", "--timeout", "240", "app:server"]
