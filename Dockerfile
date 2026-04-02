FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn

COPY . .

# Download the model at build time so startup is fast
RUN python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; AutoTokenizer.from_pretrained('facebook/xglm-564M'); AutoModelForCausalLM.from_pretrained('facebook/xglm-564M')"

EXPOSE 8000

CMD ["python", "api.py"]
