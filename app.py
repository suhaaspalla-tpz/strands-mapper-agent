"""
Flask API for the Strands Mapper Agent
========================================
Endpoints:
  POST /mapper/normalize        — Full pipeline: QA map → VLM analysis → normalize
  POST /mapper/normalize-only   — Normalize existing QA mapping (no re-mapping)
  POST /mapper/qa-mapping       — Run only the QA Mapping Agent
  POST /mapper/vlm-analyze      — Run only the VLM Analyzer Agent
  POST /mapper/question-analyze — Analyze question types (MCQ, calc, diagram, etc.)
  GET  /mapper/health           — Health check
"""

import logging
import traceback

from flask import Flask, request, jsonify

from config import Config
from agents.normalizer_agent import NormalizerAgent
from agents.qa_mapping_agent import QAMappingAgent
from agents.vlm_analyzer_agent import VLMAnalyzerAgent
from agents.question_analyzer_agent import QuestionAnalyzerAgent

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)

# Lazy-initialised agents
_normalizer: NormalizerAgent | None = None
_qa_agent: QAMappingAgent | None = None
_vlm_agent: VLMAnalyzerAgent | None = None
_question_analyzer: QuestionAnalyzerAgent | None = None


def _get_normalizer() -> NormalizerAgent:
    global _normalizer
    if _normalizer is None:
        Config.validate()
        _normalizer = NormalizerAgent()
    return _normalizer


def _get_qa_agent() -> QAMappingAgent:
    global _qa_agent
    if _qa_agent is None:
        Config.validate()
        _qa_agent = QAMappingAgent()
    return _qa_agent


def _get_vlm_agent() -> VLMAnalyzerAgent:
    global _vlm_agent
    if _vlm_agent is None:
        _vlm_agent = VLMAnalyzerAgent()
    return _vlm_agent


def _get_question_analyzer() -> QuestionAnalyzerAgent:
    global _question_analyzer
    if _question_analyzer is None:
        Config.validate()
        _question_analyzer = QuestionAnalyzerAgent()
    return _question_analyzer


# ---------------------------------------------------------------------------
# Helper — extract common request params
# ---------------------------------------------------------------------------

def _extract_params(data: dict) -> tuple:
    """Extract and validate required params from request body."""
    sid = data.get("sid")
    uuid = data.get("question_paper_uuid")
    subid = data.get("subid")
    roll = data.get("roll_no")

    missing = []
    if not sid:
        missing.append("sid")
    if not uuid:
        missing.append("question_paper_uuid")
    if not subid:
        missing.append("subid")
    if not roll:
        missing.append("roll_no")

    if missing:
        return None, None, None, None, f"Missing required fields: {', '.join(missing)}"

    return sid, uuid, subid, roll, None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.route("/mapper/normalize", methods=["POST"])
def normalize():
    """
    Full pipeline: QA Mapping → VLM Analysis → Normalize → Update.

    JSON body:
        {
            "sid": "uuid",
            "question_paper_uuid": "uuid",
            "subid": "uuid",
            "roll_no": "string",
            "auto_update": true,   // optional, default false
            "top_k": 3             // optional, default from config
        }
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Missing JSON body"}), 400

    sid, uuid, subid, roll, err = _extract_params(data)
    if err:
        return jsonify({"success": False, "error": err}), 400

    auto_update = data.get("auto_update", False)
    top_k = data.get("top_k", Config.QA_TOP_K)

    try:
        agent = _get_normalizer()
        result = agent.run_full_pipeline(
            sid=sid,
            question_paper_uuid=uuid,
            subid=subid,
            roll_no=roll,
            auto_update=auto_update,
            top_k=top_k,
        )
        status = 200 if result.get("success") else 500
        return jsonify(result), status

    except Exception as e:
        logger.exception("Full pipeline failed")
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }), 500


@app.route("/mapper/normalize-only", methods=["POST"])
def normalize_only():
    """
    Normalize-only: Fetch existing QA mapping, normalize, optionally update.

    JSON body: same as /normalize (minus top_k).
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Missing JSON body"}), 400

    sid, uuid, subid, roll, err = _extract_params(data)
    if err:
        return jsonify({"success": False, "error": err}), 400

    auto_update = data.get("auto_update", False)

    try:
        agent = _get_normalizer()
        result = agent.run_normalize_only(
            sid=sid,
            question_paper_uuid=uuid,
            subid=subid,
            roll_no=roll,
            auto_update=auto_update,
        )
        status = 200 if result.get("success") else 500
        return jsonify(result), status

    except Exception as e:
        logger.exception("Normalize-only pipeline failed")
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }), 500


@app.route("/mapper/qa-mapping", methods=["POST"])
def qa_mapping():
    """
    Run only the QA Mapping Agent.

    JSON body: same required fields + optional top_k.
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Missing JSON body"}), 400

    sid, uuid, subid, roll, err = _extract_params(data)
    if err:
        return jsonify({"success": False, "error": err}), 400

    top_k = data.get("top_k", Config.QA_TOP_K)

    try:
        agent = _get_qa_agent()
        agent.top_k = top_k
        result = agent.run(sid=sid, question_paper_uuid=uuid, subid=subid, roll_no=roll)
        status = 200 if result.get("success") else 500
        return jsonify(result), status

    except Exception as e:
        logger.exception("QA Mapping failed")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/mapper/vlm-analyze", methods=["POST"])
def vlm_analyze():
    """
    Run only the VLM Analyzer Agent.

    JSON body: same required fields.
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Missing JSON body"}), 400

    sid, uuid, subid, roll, err = _extract_params(data)
    if err:
        return jsonify({"success": False, "error": err}), 400

    try:
        agent = _get_vlm_agent()
        result = agent.run(sid=sid, question_paper_uuid=uuid, subid=subid, roll_no=roll)

        # vlm_page_lookup is not JSON-serialisable as-is (int keys)
        if result.get("vlm_page_lookup"):
            result["vlm_page_lookup"] = {
                str(k): v for k, v in result["vlm_page_lookup"].items()
            }

        status = 200 if result.get("success") else 500
        return jsonify(result), status

    except Exception as e:
        logger.exception("VLM Analysis failed")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/mapper/health", methods=["GET"])
def health():
    """Health check."""
    return jsonify({
        "status": "healthy",
        "service": "strands-mapper-agent",
        "agents": {
            "qa_mapping": Config.QA_MODEL,
            "normalizer": Config.NORMALIZER_MODEL,
            "embedding": Config.EMBEDDING_MODEL,
            "question_analyzer": "active",
        },
    })


@app.route("/mapper/question-analyze", methods=["POST"])
def question_analyze():
    """
    Analyze question types for a question paper.

    JSON body: { "question_paper_uuid": "uuid" }
    Returns classified question types with search hints.
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Missing JSON body"}), 400

    uuid = data.get("question_paper_uuid")
    if not uuid:
        return jsonify({"success": False, "error": "Missing question_paper_uuid"}), 400

    try:
        from tools.api_tools import fetch_reference_questions
        ref_result = fetch_reference_questions(uuid)
        if not ref_result["success"]:
            return jsonify(ref_result), 500

        analyzer = _get_question_analyzer()
        analyzed = analyzer.analyze_questions(ref_result["data"])

        return jsonify({
            "success": True,
            "question_paper_uuid": uuid,
            "total_questions": len(analyzed),
            "questions": analyzed,
        })

    except Exception as e:
        logger.exception("Question analysis failed")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/mapper/debug", methods=["POST"])
def debug_mapping():
    """
    Debug endpoint: diagnose why specific questions fail to map.

    JSON body:
        {
            "sid": "uuid",
            "question_paper_uuid": "uuid",
            "subid": "uuid",
            "roll_no": "string",
            "question_numbers": [3, 7],  // optional — debug all if omitted
            "dry_run": false              // optional — skip LLM calls
        }
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Missing JSON body"}), 400

    sid, uuid, subid, roll, err = _extract_params(data)
    if err:
        return jsonify({"success": False, "error": err}), 400

    question_numbers = data.get("question_numbers")
    dry_run = data.get("dry_run", False)
    diagram_detection_json = data.get("diagram_detection_json")

    try:
        from debug_mapper import run_debug_diagnostic
        report = run_debug_diagnostic(
            sid=sid,
            question_paper_uuid=uuid,
            subid=subid,
            roll_no=roll,
            question_numbers=question_numbers,
            dry_run=dry_run,
            diagram_detection_json=diagram_detection_json,
        )
        return jsonify({"success": True, "report": report}), 200

    except Exception as e:
        logger.exception("Debug diagnostic failed")
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }), 500


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info(
        f"Starting Strands Mapper Agent API on port {Config.FLASK_PORT}..."
    )
    app.run(host="0.0.0.0", port=Config.FLASK_PORT, debug=True)
