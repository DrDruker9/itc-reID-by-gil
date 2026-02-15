"""
Flask web server for the MTMC dashboard.
Streams pipeline events to the browser via Server-Sent Events (SSE).
Serves the dashboard UI at /.
Supports uploading two video files via the UI before starting.
"""
import base64
import json
import queue
import time
import os
import yaml
from flask import Flask, Response, render_template, jsonify, request
from werkzeug.utils import secure_filename

from ..pipeline import MTMCPipeline

# Where uploaded videos are stored
UPLOAD_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "uploads",
)


def create_app(config_path: str | None = None) -> Flask:
    """Create and configure the Flask app."""
    template_dir = os.path.join(os.path.dirname(__file__), "templates")
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB

    # Load config
    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    app.config["MTMC_CFG"] = cfg

    # Ensure upload directory exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # Shared event queue between pipeline and SSE
    event_queue: queue.Queue = queue.Queue(maxsize=200)
    app.config["EVENT_QUEUE"] = event_queue

    # Pipeline (lazy init)
    app.config["PIPELINE"] = None
    # Track uploaded video paths (set by /api/upload)
    app.config["UPLOADED_VIDEOS"] = {"cam1": None, "cam2": None}

    @app.route("/")
    def index():
        return render_template("index.html", cfg=cfg)

    @app.route("/api/config")
    def get_config():
        return jsonify(cfg)

    @app.route("/api/upload", methods=["POST"])
    def upload_videos():
        """Upload one or two video files. Form fields: cam1, cam2."""
        saved = {}
        for key in ("cam1", "cam2"):
            if key in request.files:
                f = request.files[key]
                if f.filename:
                    fname = secure_filename(f.filename)
                    dest = os.path.join(UPLOAD_FOLDER, f"{key}_{fname}")
                    f.save(dest)
                    app.config["UPLOADED_VIDEOS"][key] = dest
                    saved[key] = fname
        if not saved:
            return jsonify({"error": "No video files received"}), 400
        return jsonify({"status": "uploaded", "files": saved})

    @app.route("/api/start", methods=["POST"])
    def start_pipeline():
        if app.config["PIPELINE"] is not None and app.config["PIPELINE"].running:
            return jsonify({"status": "already_running"})

        # Allow runtime overrides from the UI
        data = request.get_json(silent=True) or {}
        if "expected_seconds" in data:
            cfg["travel_time"]["expected_seconds"] = float(data["expected_seconds"])
        if "tolerance_seconds" in data:
            cfg["travel_time"]["tolerance_seconds"] = float(data["tolerance_seconds"])
        if "confidence_threshold" in data:
            cfg["matching"]["confidence_threshold"] = float(data["confidence_threshold"])

        # Use uploaded videos if available; otherwise fall back to config
        uploaded = app.config["UPLOADED_VIDEOS"]
        if uploaded["cam1"]:
            cfg["cameras"]["cam1"]["video_path"] = uploaded["cam1"]
            cfg["cameras"]["cam1"]["name"] = os.path.basename(uploaded["cam1"])
        if uploaded["cam2"]:
            cfg["cameras"]["cam2"]["video_path"] = uploaded["cam2"]
            cfg["cameras"]["cam2"]["name"] = os.path.basename(uploaded["cam2"])

        # Validate that both video paths exist
        for cam_key in ("cam1", "cam2"):
            vpath = cfg["cameras"][cam_key]["video_path"]
            if not os.path.isfile(vpath):
                return jsonify({"status": "error",
                                "message": f"Video not found: {vpath}. "
                                           f"Please upload both videos first."}), 400

        pipeline = MTMCPipeline(cfg, event_queue)
        app.config["PIPELINE"] = pipeline
        pipeline.start()
        return jsonify({"status": "started"})

    @app.route("/api/stop", methods=["POST"])
    def stop_pipeline():
        pipeline = app.config.get("PIPELINE")
        if pipeline and pipeline.running:
            pipeline.stop()
            return jsonify({"status": "stopped"})
        return jsonify({"status": "not_running"})

    @app.route("/api/matches")
    def get_matches():
        pipeline = app.config.get("PIPELINE")
        if not pipeline:
            return jsonify([])
        matches = []
        for m in pipeline.matches:
            matches.append({
                "cam1_track_id": m.cam1_track_id,
                "cam2_track_id": m.cam2_track_id,
                "appearance_score": round(m.appearance_score, 3),
                "temporal_score": round(m.temporal_score, 3),
                "confidence": round(m.confidence, 3),
                "travel_time": round(m.travel_time, 1),
            })
        return jsonify(matches)

    @app.route("/api/stream")
    def event_stream():
        """SSE endpoint — streams pipeline events to the browser."""
        def generate():
            while True:
                try:
                    event = event_queue.get(timeout=1.0)
                except queue.Empty:
                    # Send heartbeat to keep connection alive
                    yield "data: {\"type\": \"heartbeat\"}\n\n"
                    continue

                event_type = event.get("type", "unknown")

                if event_type == "frame":
                    # Encode JPEG frames as base64 for the browser
                    payload = {k: v for k, v in event.items()
                               if k not in ("cam1_jpg", "cam2_jpg")}
                    payload["type"] = "frame"
                    if "cam1_jpg" in event and event["cam1_jpg"]:
                        payload["cam1_img"] = base64.b64encode(event["cam1_jpg"]).decode("ascii")
                    if "cam2_jpg" in event and event["cam2_jpg"]:
                        payload["cam2_img"] = base64.b64encode(event["cam2_jpg"]).decode("ascii")
                    yield f"data: {json.dumps(payload)}\n\n"

                elif event_type == "match":
                    # Encode match crops as base64
                    payload = {k: v for k, v in event.items()}
                    yield f"data: {json.dumps(payload)}\n\n"

                elif event_type == "done":
                    yield f"data: {json.dumps(event)}\n\n"
                    break

                else:
                    yield f"data: {json.dumps(event)}\n\n"

        return Response(generate(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
