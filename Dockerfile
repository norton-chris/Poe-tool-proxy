FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY proxy.py .
COPY tool_handler.py .
COPY models.yaml .
COPY tests /app/tests/

CMD ["python", "proxy.py"]
