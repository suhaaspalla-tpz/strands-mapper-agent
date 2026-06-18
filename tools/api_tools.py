"""
API Tools for the Strands Mapper Agent
=======================================
Strands @tool-decorated functions that interact with the Django backend.
Mirrors the data-fetch and update methods from the Answer Sheet Service.
"""

import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests

from config import Config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper — shared HTTP GET with retries
# ---------------------------------------------------------------------------

def _api_get(url: str, timeout: int = 30) -> Optional[Dict]:
    """Perform a GET request with error handling."""
    try:
        response = requests.get(url, timeout=timeout)
        if response.status_code != 200:
            logger.warning(f"HTTP {response.status_code} from {url}")
            return None
        return response.json()
    except requests.exceptions.Timeout:
        logger.error(f"Timeout from {url}")
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"Request error from {url}: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error from {url}: {e}")
        return None


# ---------------------------------------------------------------------------
# Tool 1: Fetch Reference Questions
# ---------------------------------------------------------------------------

def fetch_reference_questions(question_paper_uuid: str) -> Dict[str, Any]:
    """
    Fetch reference questions from the Django API.

    Args:
        question_paper_uuid: UUID of the question paper.

    Returns:
        Dict with 'success' bool and 'data' (list of reference questions) or 'error'.
    """
    url = f"{Config.DJANGO_API_BASE}/qp-data/uuid/{question_paper_uuid}/"
    logger.info(f"Fetching reference questions from: {url}")

    data = _api_get(url)
    if not data:
        return {"success": False, "error": f"Failed to fetch from {url}"}

    if not data.get("success", False):
        return {"success": False, "error": "API returned success=False"}

    qp_data = data.get("data", {})
    reference_json = qp_data.get("reference_json", [])

    # Validate structure
    valid_questions = []
    for i, ref in enumerate(reference_json):
        if isinstance(ref, dict) and "question" in ref and "reference_answer" in ref:
            valid_questions.append(ref)
        else:
            logger.warning(f"Invalid reference question structure at index {i}")

    logger.info(f"Validated {len(valid_questions)} reference questions")
    return {"success": True, "data": valid_questions}


# ---------------------------------------------------------------------------
# Tool 2: Fetch Chunk Data
# ---------------------------------------------------------------------------

def fetch_chunk_data(
    sid: str,
    question_paper_uuid: str,
    subid: str,
    roll_no: str,
) -> Dict[str, Any]:
    """
    Fetch OCR text chunks from the Django API.

    Args:
        sid: Session ID (UUID).
        question_paper_uuid: Question Paper UUID.
        subid: Subject ID (UUID).
        roll_no: Student roll number.

    Returns:
        Dict with 'success' bool and 'data' (chunk list + metadata) or 'error'.
    """
    url = (
        f"{Config.DJANGO_API_BASE}/chunk-data/"
        f"sid/{sid}/uuid/{question_paper_uuid}/subid/{subid}/roll/{roll_no}/"
    )
    logger.info(f"Fetching chunk data from: {url}")

    data = _api_get(url)
    if not data:
        return {"success": False, "error": f"Failed to fetch from {url}"}

    if not data.get("success", False):
        return {"success": False, "error": "API returned success=False"}

    chunk_data = data.get("data", {}).get("chunk_data", {})
    chunks = chunk_data.get("chunks", [])

    if not chunks:
        return {"success": False, "error": "No chunks found in chunk_data"}

    logger.info(f"Successfully extracted {len(chunks)} chunks")
    return {
        "success": True,
        "data": {
            "chunks": chunks,
            "total_chunks": len(chunks),
            "total_pages": chunk_data.get("total_pages", 0),
        },
    }


# ---------------------------------------------------------------------------
# Tool 2b: Fetch Raw OCR Data (with bounding boxes)
# ---------------------------------------------------------------------------

def fetch_ocr_data(
    sid: str,
    question_paper_uuid: str,
    subid: str,
    roll_no: str,
) -> Dict[str, Any]:
    """
    Fetch raw OCR data with bounding boxes and confidence scores.

    Each page contains lines with:
      - text: the OCR'd text
      - boundingBox: [x0, y0, x1, y1] pixel coordinates
      - confidence: 0.0–1.0 OCR confidence

    Args:
        sid: Session ID (UUID).
        question_paper_uuid: Question Paper UUID.
        subid: Subject ID (UUID).
        roll_no: Student roll number.

    Returns:
        Dict with 'success' bool and 'data' (list of page OCR records) or 'error'.
    """
    url = (
        f"{Config.DJANGO_API_BASE}/ocr-data/"
        f"sid/{sid}/uuid/{question_paper_uuid}/subid/{subid}/roll/{roll_no}/"
    )
    logger.info(f"Fetching raw OCR data from: {url}")

    data = _api_get(url)
    if not data:
        return {"success": False, "error": f"Failed to fetch from {url}"}

    if not data.get("success", False):
        return {"success": False, "error": "API returned success=False"}

    pages = data.get("pages", [])
    if not pages:
        return {"success": False, "error": "No pages found in OCR data"}

    # Extract per-page OCR lines with bounding boxes
    ocr_pages = []
    for page_record in pages:
        page_number = page_record.get("page_number", 0)
        ocr_data = page_record.get("ocr_data", {})
        extracted_text = []

        if isinstance(ocr_data, dict):
            extracted_text = ocr_data.get("extracted_text", [])
        elif isinstance(ocr_data, list):
            extracted_text = ocr_data

        # Validate and normalize line structure
        lines = []
        for item in extracted_text:
            if not isinstance(item, dict) or "text" not in item:
                continue
            line = {
                "text": item["text"],
                "boundingBox": item.get("boundingBox", []),
                "confidence": item.get("confidence"),
            }
            lines.append(line)

        ocr_pages.append({
            "page_number": page_number,
            "lines": lines,
            "line_count": len(lines),
        })

    total_lines = sum(p["line_count"] for p in ocr_pages)
    logger.info(
        f"Fetched raw OCR: {len(ocr_pages)} pages, {total_lines} total lines"
    )
    return {"success": True, "data": ocr_pages}


# ---------------------------------------------------------------------------
# Tool 3: Fetch VLM JSON (page-level analysis)
# ---------------------------------------------------------------------------

def fetch_vlm_json(
    sid: str,
    question_paper_uuid: str,
    subid: str,
    roll_no: str,
) -> Dict[str, Any]:
    """
    Fetch raw VLM page-level analysis JSON from Django.

    Args:
        sid: Session ID (UUID).
        question_paper_uuid: Question Paper UUID.
        subid: Subject ID (UUID).
        roll_no: Student roll number.

    Returns:
        Dict with 'success' bool and 'data' (vlm_json with pages) or 'error'.
    """
    url = (
        f"{Config.DJANGO_API_BASE}/qa-data/"
        f"sid/{sid}/uuid/{question_paper_uuid}/subid/{subid}/roll/{roll_no}/"
    )
    logger.info(f"Fetching VLM JSON from: {url}")

    data = _api_get(url)
    if not data:
        return {"success": False, "error": f"Failed to fetch from {url}"}

    if not data.get("success", False):
        return {"success": False, "error": "API returned success=False"}

    vlm_json = data.get("data", {}).get("vlm_json")

    # Parse if string
    if isinstance(vlm_json, str):
        try:
            vlm_json = json.loads(vlm_json)
        except (json.JSONDecodeError, TypeError):
            return {"success": False, "error": "vlm_json is not valid JSON"}

    if vlm_json and isinstance(vlm_json, dict) and "pages" in vlm_json:
        logger.info(f"Fetched VLM data with {len(vlm_json['pages'])} pages")
        return {"success": True, "data": vlm_json}

    return {"success": False, "error": "vlm_json not found or invalid format"}


# ---------------------------------------------------------------------------
# Tool 4: Fetch existing QA Mapping JSON
# ---------------------------------------------------------------------------

def fetch_qa_mapping_json(
    sid: str,
    question_paper_uuid: str,
    subid: str,
    roll_no: str,
) -> Dict[str, Any]:
    """
    Fetch existing QA mapping data from Django.
    Tries multiple endpoints and field names.

    Args:
        sid: Session ID (UUID).
        question_paper_uuid: Question Paper UUID.
        subid: Subject ID (UUID).
        roll_no: Student roll number.

    Returns:
        Dict with 'success' bool and 'data' (QA mapping list) or 'error'.
    """
    base = Config.DJANGO_API_BASE
    endpoints = [
        f"{base}/qa-data/sid/{sid}/uuid/{question_paper_uuid}/subid/{subid}/roll/{roll_no}/qa-json/",
        f"{base}/qa-data/sid/{sid}/uuid/{question_paper_uuid}/subid/{subid}/roll/{roll_no}/",
    ]

    last_error = ""
    for url in endpoints:
        logger.info(f"Trying endpoint for QA data: {url}")
        data = _api_get(url)
        if not data:
            last_error = f"Failed to fetch from {url}"
            continue

        qa_mapping = _extract_qa_mapping(data)
        if qa_mapping:
            logger.info(f"✅ Found QA mapping with {len(qa_mapping)} questions from {url}")
            return {"success": True, "data": qa_mapping}
        else:
            last_error = f"No QA mapping found in response from {url}"

    return {"success": False, "error": last_error}


def _extract_qa_mapping(data: Any) -> Optional[List[Dict]]:
    """Extract QA mapping list from an API response, trying multiple structures."""
    if not isinstance(data, dict):
        if isinstance(data, list):
            return _validate_qa_list(data)
        return None

    search_targets = [data]
    if isinstance(data.get("data"), dict):
        search_targets.append(data["data"])

    field_names = [
        "qa_json", "qa_mapping", "qa_mapping_json",
        "normalized_json", "questions", "data", "results",
    ]

    for target in search_targets:
        for field_name in field_names:
            field_data = target.get(field_name)
            if field_data is None:
                continue

            if isinstance(field_data, str):
                try:
                    field_data = json.loads(field_data)
                except (json.JSONDecodeError, TypeError):
                    continue

            if isinstance(field_data, list):
                result = _validate_qa_list(field_data)
                if result:
                    return result

            if isinstance(field_data, dict):
                for subkey in ["qa_mapping", "data", "questions"]:
                    sub = field_data.get(subkey)
                    if isinstance(sub, list):
                        result = _validate_qa_list(sub)
                        if result:
                            return result

    # Last resort: scan ALL fields
    for target in search_targets:
        for key, val in target.items():
            if key in field_names:
                continue
            if isinstance(val, str):
                try:
                    val = json.loads(val)
                except Exception:
                    continue
            if isinstance(val, list):
                result = _validate_qa_list(val)
                if result:
                    return result

    return None


def _validate_qa_list(lst: Any) -> Optional[List[Dict]]:
    """Check if a list contains QA mapping items with student_answer."""
    if not lst or not isinstance(lst, list):
        return None
    first = lst[0]
    if isinstance(first, dict) and "student_answer" in first:
        return lst
    return None


# ---------------------------------------------------------------------------
# Tool 4b: Save QA Mapping to DB (via webhook)
# ---------------------------------------------------------------------------

def save_qa_mapping_to_db(
    sid: str,
    question_paper_uuid: str,
    subid: str,
    roll_no: str,
    qa_mapping: List[Dict],
    successful_extractions: int = 0,
) -> Dict[str, Any]:
    """
    Save QA mapping results to the Django database via webhook POST.

    Mirrors the answer_sheet_service's send_webhook_notification() which
    POSTs QA mapping data to the /api/qa-data/process-qa-json/ endpoint,
    saving it into the qa_json field of the QAData model.

    Args:
        sid: Session ID (UUID).
        question_paper_uuid: Question Paper UUID.
        subid: Subject ID (UUID).
        roll_no: Student roll number.
        qa_mapping: The QA mapping data list.
        successful_extractions: Count of successfully extracted answers.

    Returns:
        Dict with 'success' bool and 'message'.
    """
    webhook_url = Config.QA_WEBHOOK_URL
    if not webhook_url:
        return {"success": False, "message": "No QA_WEBHOOK_URL configured"}

    payload = {
        "data": {
            "sid": sid,
            "roll_no": roll_no,
            "question_paper_uuid": question_paper_uuid,
            "subid": subid,
            "qa_mapping": qa_mapping,
            "total_questions_processed": len(qa_mapping),
            "successful_extractions": successful_extractions,
            "processing_timestamp": datetime.now().isoformat(),
        }
    }

    logger.info(f"Saving QA mapping to DB via webhook: {webhook_url}")

    result = send_webhook(webhook_url, payload, Config.WEBHOOK_MAX_RETRIES)
    if result["success"]:
        logger.info("✅ QA mapping saved to DB successfully")
    else:
        logger.error(f"❌ Failed to save QA mapping to DB: {result['message']}")

    return result


# ---------------------------------------------------------------------------
# Tool 5: Update normalized JSON to API
# ---------------------------------------------------------------------------

def update_normalized_json(
    sid: str,
    question_paper_uuid: str,
    subid: str,
    roll_no: str,
    normalized_data: List[Dict],
) -> Dict[str, Any]:
    """
    Update the normalized JSON back to the Django API.

    Args:
        sid: Session ID (UUID).
        question_paper_uuid: Question Paper UUID.
        subid: Subject ID (UUID).
        roll_no: Student roll number.
        normalized_data: The normalized JSON data list.

    Returns:
        Dict with 'success' bool and 'message'.
    """
    url = (
        f"{Config.DJANGO_API_BASE}/qa-data/"
        f"sid/{sid}/uuid/{question_paper_uuid}/subid/{subid}/roll/{roll_no}/"
        f"normalized/update/"
    )
    logger.info(f"Updating normalized data to: {url}")

    try:
        payload = {"normalized_json": normalized_data}
        response = requests.put(url, json=payload, timeout=30)
        response.raise_for_status()
        logger.info("Successfully updated normalized_json field in API")
        return {"success": True, "message": "Successfully updated normalized data"}
    except requests.exceptions.Timeout:
        return {"success": False, "message": "Request timeout while updating data"}
    except requests.exceptions.RequestException as e:
        error_msg = f"API Update Error: {e}"
        logger.error(error_msg)
        return {"success": False, "message": error_msg}
    except Exception as e:
        return {"success": False, "message": f"Unexpected Error: {e}"}


# ---------------------------------------------------------------------------
# Tool 6: Send webhook notification
# ---------------------------------------------------------------------------

def send_webhook(
    webhook_url: str,
    data: Dict[str, Any],
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Send results to a webhook URL with retry logic.

    Args:
        webhook_url: Target webhook URL.
        data: Payload to send.
        max_retries: Number of retry attempts.

    Returns:
        Dict with 'success' bool and 'message'.
    """
    if not webhook_url:
        return {"success": False, "message": "No webhook URL provided"}

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Webhook attempt {attempt}/{max_retries} to {webhook_url}")
            response = requests.post(
                webhook_url,
                json=data,
                timeout=Config.WEBHOOK_TIMEOUT,
                headers={"Content-Type": "application/json"},
            )

            if response.status_code in (200, 201, 202):
                logger.info(f"✅ Webhook sent successfully (HTTP {response.status_code})")
                return {"success": True, "message": f"HTTP {response.status_code}"}
            else:
                logger.warning(
                    f"Webhook attempt {attempt} got HTTP {response.status_code}: "
                    f"{response.text[:200]}"
                )
        except requests.exceptions.Timeout:
            logger.warning(f"Webhook attempt {attempt} timed out")
        except requests.exceptions.RequestException as e:
            logger.warning(f"Webhook attempt {attempt} failed: {e}")

        if attempt < max_retries:
            time.sleep(2 ** attempt)  # Exponential backoff

    return {"success": False, "message": f"All {max_retries} webhook attempts failed"}


# ---------------------------------------------------------------------------
# Tool: Fetch Diagram Detection JSON
# ---------------------------------------------------------------------------

def fetch_diagram_detection_json(
    sid: str,
    question_paper_uuid: str,
    subid: str,
    roll_no: str,
    page_numbers: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Fetch diagram detection results from the per-page OCR data endpoint.

    Iterates through each page and aggregates all diagrams into a single list.
    page_numbers: list of int page numbers to query (e.g. [1, 2, 3]).
                  If None, tries pages 1–30 and stops on the first 404.

    Returns:
        Dict with 'success' bool and 'data' (aggregated diagram detection) or 'error'.
    """
    base = Config.DJANGO_API_BASE
    all_diagrams: List[Dict] = []
    pages_checked = 0
    pages_with_data = 0

    if page_numbers is None:
        # Auto-discover: try 1–30, stop on first 404
        candidate_pages = list(range(1, 31))
        stop_on_404 = True
    else:
        candidate_pages = page_numbers
        stop_on_404 = False

    for page_num in candidate_pages:
        url = (
            f"{base}/ocr-data/sid/{sid}/uuid/{question_paper_uuid}/"
            f"subid/{subid}/roll/{roll_no}/page/{page_num}/diagram-detection/"
        )
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 404:
                if stop_on_404:
                    logger.debug(f"Page {page_num}: 404 — stopping auto-discovery")
                    break
                continue
            if resp.status_code != 200:
                logger.debug(f"Page {page_num}: HTTP {resp.status_code} — skipping")
                continue

            data = resp.json()
            ddj = data.get("diagram_detection_json") or {}
            if isinstance(ddj, str):
                import json as _json
                try:
                    ddj = _json.loads(ddj)
                except Exception:
                    ddj = {}

            diagrams = ddj.get("diagrams", [])
            pages_checked += 1
            if diagrams:
                for d in diagrams:
                    d["page_number"] = page_num  # ensure page_number is set
                all_diagrams.extend(diagrams)
                pages_with_data += 1
                logger.info(
                    f"Page {page_num}: fetched {len(diagrams)} diagram(s)"
                )
            else:
                logger.debug(f"Page {page_num}: no diagrams")

        except Exception as e:
            logger.warning(f"Page {page_num}: error fetching diagram data — {e}")

    if not all_diagrams and pages_checked == 0:
        return {
            "success": False,
            "error": f"No diagram detection data found for roll_no={roll_no}",
        }

    logger.info(
        f"Diagram fetch complete: {len(all_diagrams)} total diagrams "
        f"from {pages_with_data}/{pages_checked} pages"
    )
    return {
        "success": True,
        "data": {
            "status": "completed",
            "total_diagrams_detected": len(all_diagrams),
            "diagrams": all_diagrams,
        },
    }

