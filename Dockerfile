FROM python:3.11-slim

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    TF_CPP_MIN_LOG_LEVEL=2 \
    DOODLEBUD_DB=/tmp/doodlebud.sqlite3
# For data that survives restarts, enable persistent storage on the Space
# and change the line above to: DOODLEBUD_DB=/data/doodlebud.sqlite3

WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .

EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
