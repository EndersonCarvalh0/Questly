FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/home/questly/modelos \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home questly \
    && install -d -o questly -g questly /home/questly/modelos
COPY . .
USER questly
EXPOSE 8501
CMD ["sh", "-c", "python -m alembic upgrade head && exec python -m streamlit run app.py --server.headless true --server.address 0.0.0.0"]
