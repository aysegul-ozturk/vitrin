# Vitrin demo: a thin Streamlit client; all data comes from the API.
FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY requirements-demo.txt .
RUN pip install -r requirements-demo.txt
COPY demo/app.py demo/app.py
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"
CMD ["streamlit", "run", "demo/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--client.toolbarMode=viewer"]
