FROM python:3.11-slim-bookworm

# 运行时环境变量：不写 .pyc、日志直出，便于 Compose 日志排查。
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000

WORKDIR /app

# 先装依赖以利用 Docker 层缓存。
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 仅复制运行所需的包（模板与静态资源位于 packlab/ 包内）。
COPY packlab ./packlab

EXPOSE 8000

# 容器级健康检查：直接探测 Flask 健康路由。
HEALTHCHECK --interval=10s --timeout=4s --start-period=5s --retries=6 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).status == 200 else 1)"

# 单 worker 足够（NumPy 实验页，请求轻量）；线程/多 worker 会让种子与日志复杂化。
CMD ["gunicorn", "-w", "1", "--threads", "4", "-b", "0.0.0.0:8000", "--timeout", "120", "packlab.web:app"]
