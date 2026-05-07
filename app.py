"""
Social Network Influence Analysis
Main Flask Application Entry Point
"""

from flask import Flask, render_template, request, redirect, url_for, jsonify, session
import os
import json
import pandas as pd
import networkx as nx
import numpy as np
from werkzeug.utils import secure_filename
from analysis.graph_analysis import GraphAnalyzer

# ─── App Configuration ────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "snia_secret_key_2024"

UPLOAD_FOLDER = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"csv"}
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join("static", "graphs"), exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    """Landing / Home page."""
    return render_template("home.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Dataset upload page."""
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("upload.html", error="No file part in request.")

        file = request.files["file"]
        if file.filename == "":
            return render_template("upload.html", error="No file selected.")

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            session["dataset"] = filepath
            return redirect(url_for("analysis"))
        else:
            return render_template("upload.html", error="Only CSV files are allowed.")

    return render_template("upload.html")


@app.route("/analysis")
def analysis():
    """Analysis results page."""
    dataset_path = session.get("dataset")
    if not dataset_path or not os.path.exists(dataset_path):
        return redirect(url_for("upload"))

    try:
        analyzer = GraphAnalyzer(dataset_path)
        results = analyzer.run_full_analysis()
        return render_template("analysis.html", results=results)
    except Exception as e:
        return render_template("upload.html", error=f"Analysis failed: {str(e)}")


@app.route("/dashboard")
def dashboard():
    """Main analytics dashboard."""
    dataset_path = session.get("dataset")
    if not dataset_path or not os.path.exists(dataset_path):
        # Load sample dataset for demo
        dataset_path = os.path.join("static", "sample_data", "sample_network.csv")

    try:
        analyzer = GraphAnalyzer(dataset_path)
        results = analyzer.run_full_analysis()
        return render_template("dashboard.html", results=results)
    except Exception as e:
        return render_template("dashboard.html", results=None, error=str(e))


@app.route("/api/graph-data")
def graph_data():
    """API endpoint: returns graph JSON for interactive visualization."""
    dataset_path = session.get("dataset")
    if not dataset_path or not os.path.exists(dataset_path):
        dataset_path = os.path.join("static", "sample_data", "sample_network.csv")

    try:
        analyzer = GraphAnalyzer(dataset_path)
        data = analyzer.get_graph_json()
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/search")
def search_node():
    """API endpoint: search a node by name."""
    query = request.args.get("q", "").strip().lower()
    dataset_path = session.get("dataset")
    if not dataset_path or not os.path.exists(dataset_path):
        dataset_path = os.path.join("static", "sample_data", "sample_network.csv")

    try:
        analyzer = GraphAnalyzer(dataset_path)
        results = analyzer.search_node(query)
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/use-sample")
def use_sample():
    """Use the built-in sample dataset."""
    sample_path = os.path.join("static", "sample_data", "sample_network.csv")
    session["dataset"] = sample_path
    return redirect(url_for("dashboard"))


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)
