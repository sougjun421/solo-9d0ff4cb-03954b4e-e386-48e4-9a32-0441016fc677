"""Flask 试验页与 JSON API。

路由：
* ``GET  /``              组批试验页面；
* ``GET  /api/health``    健康检查（容器 HEALTHCHECK / Compose 探测用）；
* ``GET  /api/example``   内置示例输入（普通示例 + 单篇超限示例）；
* ``POST /api/run``       解析输入 -> 三种跑法实跑 -> 对照结果 JSON。

本地直接运行：``python -m packlab.web``（监听 0.0.0.0:8000）。
容器内由 gunicorn 以 ``packlab.web:app`` 启动。
"""
from __future__ import annotations

import logging
import os
import traceback
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from . import config
from .core import outcome_to_dict, run_experiment
from .tokens import LabError, parse_config, parse_request_docs

logger = logging.getLogger("packlab.web")

# 模板与静态资源位于本包内；用 __file__ 定位，避免 `python -m packlab.web`
# （__name__ == "__main__"）时按当前工作目录误找 templates/。
_PACKAGE_DIR = Path(__file__).resolve().parent


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_PACKAGE_DIR / "templates"),
        static_folder=str(_PACKAGE_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    # 中文错误与结果直接以 UTF-8 输出，便于 curl / 日志 / 外部检查器读取。
    app.json.ensure_ascii = False

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> tuple[Any, int]:
        return jsonify(
            {
                "ok": True,
                "service": "packlab-experiment",
                "version": "1.0.0",
                "mode": "numpy-single-head-causal-attention",
            }
        ), 200

    @app.get("/api/example")
    def example() -> tuple[Any, int]:
        return jsonify(
            {
                "ok": True,
                "sample": {
                    "text": config.SAMPLE_TEXT,
                    **config.SAMPLE_CONFIG,
                },
                "overcap_sample": {
                    "text": config.OVERCAP_TEXT,
                    **config.OVERCAP_CONFIG,
                },
                "long_sample": {
                    "text": config.LONG_CROSS_BLOCK_TEXT,
                    **config.LONG_CROSS_BLOCK_CONFIG,
                },
            }
        ), 200

    @app.post("/api/run")
    def run() -> tuple[Any, int]:
        # 同时支持 application/json 与 form-urlencoded / multipart 表单。
        payload = request.get_json(silent=True)
        if payload is None:
            payload = request.form.to_dict() if request.form else {}
            # 表单里数字都是字符串，parse_config 已兼容；sequences 不会出现在表单。
        if not isinstance(payload, dict):
            return jsonify({"ok": False, "error": "请求体必须是 JSON 对象或表单。"}), 400

        try:
            cfg = parse_config(payload)
            docs = parse_request_docs(payload, cfg)
            outcome = run_experiment(docs, cfg)
            return jsonify(outcome_to_dict(outcome)), 200
        except LabError as exc:
            # 可预期的用户输入 / 组批 / 暂存 / 实算上限错误：400 + 可直接展示的中文提示。
            logger.info("预期内输入错误: %s", exc)
            body = {
                "ok": False,
                "error": str(exc),
                "error_type": getattr(exc, "error_type", "lab_error"),
            }
            details = getattr(exc, "details", None)
            if details:
                body.update(details)
            return jsonify(body), 400
        except Exception as exc:  # noqa: BLE001 - 页面需要把任何后端异常转成 JSON
            logger.exception("实验运行失败")
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": f"后端运行出错：{type(exc).__name__}: {exc}",
                        "traceback_tail": traceback.format_exc(limit=4).splitlines()[-4:],
                    }
                ),
                500,
            )

    @app.errorhandler(413)
    def too_large(_err: Any) -> tuple[Any, int]:
        return jsonify({"ok": False, "error": "请求体过大（上限 2 MiB）。"}), 413

    return app


# 供 gunicorn / flask 直接引用的 WSGI 应用。
app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, debug=False)
