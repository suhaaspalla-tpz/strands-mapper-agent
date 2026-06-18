"""
VLM Analyzer Agent (Agent 2)
==============================
Fetches and structures VLM (Vision Language Model) page-level data,
then enriches a QA mapping with visual content metadata (diagrams,
equations, tables, handwritten text).

Mirrors: restructure_service.py  (_build_vlm_page_lookup, _match_diagrams_to_qa)
         Normalizer_service.py   (_build_vlm_context_for_question)
"""

import json
import logging
from typing import Any, Dict, List, Optional

from config import Config
from tools.api_tools import fetch_vlm_json

logger = logging.getLogger(__name__)


class VLMAnalyzerAgent:
    """
    Agent 2 — VLM Analysis.

    Workflow:
      1. Fetch raw VLM page analysis from Django
      2. Build a page lookup dict (page_number → content)
      3. Given a qa_mapping, attach VLM context per question:
         - Handwritten text, equations, diagrams, tables
         - Diagram/equation/table metadata for downstream grading
      4. Return enriched qa_mapping + vlm_page_lookup
    """

    def __init__(self):
        logger.info("VLMAnalyzerAgent initialized")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        sid: str,
        question_paper_uuid: str,
        subid: str,
        roll_no: str,
        qa_mapping: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Execute VLM analysis pipeline.

        Args:
            sid, question_paper_uuid, subid, roll_no: Student identifiers.
            qa_mapping: Optional existing QA mapping to enrich with VLM data.

        Returns:
            Dict with 'success', 'vlm_page_lookup', 'vlm_data',
            and optionally 'enriched_qa_mapping'.
        """
        # 1. Fetch raw VLM JSON
        vlm_result = fetch_vlm_json(sid, question_paper_uuid, subid, roll_no)
        if not vlm_result["success"]:
            logger.warning(f"VLM data not available: {vlm_result.get('error')}")
            return {
                "success": False,
                "error": vlm_result.get("error", "VLM data unavailable"),
                "vlm_page_lookup": None,
                "vlm_data": None,
            }

        vlm_json = vlm_result["data"]

        # 2. Build page lookup
        vlm_page_lookup = self._build_vlm_page_lookup(vlm_json)
        logger.info(f"Built VLM page lookup with {len(vlm_page_lookup)} pages")

        result = {
            "success": True,
            "vlm_page_lookup": vlm_page_lookup,
            "vlm_data": vlm_json,
            "total_pages": len(vlm_page_lookup),
        }

        # 3. Enrich QA mapping if provided
        if qa_mapping:
            enriched = self._enrich_qa_mapping(qa_mapping, vlm_page_lookup)
            result["enriched_qa_mapping"] = enriched
            logger.info(f"Enriched {len(enriched)} QA items with VLM data")

        return result

    # ------------------------------------------------------------------
    # Build page lookup (mirrors restructure_service._build_vlm_page_lookup)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_vlm_page_lookup(vlm_json: Dict) -> Dict[int, Dict]:
        """
        Build a lookup dict: chunk_page_number (0-indexed) → VLM page content.

        VLM pages are 1-indexed; chunks are 0-indexed.
        Mapping: vlm_page_number - 1 = chunk_page_number
        """
        lookup = {}
        for page in vlm_json.get("pages", []):
            vlm_page_num = page.get("page_number")
            if vlm_page_num is None:
                continue

            chunk_page_num = vlm_page_num - 1  # Convert to 0-indexed
            analysis = page.get("analysis", {})

            lookup[chunk_page_num] = {
                "vlm_page_number": vlm_page_num,
                "image_url": page.get("image_url", ""),
                "page_header": analysis.get("page_header", ""),
                "student_info": analysis.get("student_info", ""),
                "section": analysis.get("section", ""),
                "questions": analysis.get("questions", []),
            }

        return lookup

    # ------------------------------------------------------------------
    # Build VLM context for normalizer (per question)
    # ------------------------------------------------------------------

    @staticmethod
    def build_vlm_context_for_question(
        source_pages: List[int],
        vlm_data: Dict,
    ) -> str:
        """
        Build VLM handwritten content context for a specific question
        based on its source pages.

        Mirrors Normalizer_service._build_vlm_context_for_question
        """
        if not vlm_data or not source_pages:
            return ""

        pages = vlm_data.get("pages", [])
        vlm_parts = []

        for page in pages:
            page_num = page.get("page_number")
            if page_num in source_pages:
                analysis = page.get("analysis", {})
                questions = analysis.get("questions", [])
                for q in questions:
                    answer_text = q.get("answer_text", "").strip()
                    if answer_text:
                        vlm_parts.append(answer_text)

        return "\n\n".join(vlm_parts) if vlm_parts else ""

    # ------------------------------------------------------------------
    # Enrich QA mapping with visual content metadata
    # (mirrors restructure_service._match_diagrams_to_qa)
    # ------------------------------------------------------------------

    def _enrich_qa_mapping(
        self,
        qa_mapping: List[Dict],
        vlm_page_lookup: Dict[int, Dict],
    ) -> List[Dict]:
        """Attach diagrams, equations, and tables from source pages to each QA item.
        
        Matching priority:
        1. Match by question_number (VLM's q_num == QA item's question_number)
        2. Fallback: page-based only if there's exactly 1 question on that page
        """
        total_diagrams = 0
        total_equations = 0
        total_tables = 0

        for idx, qa_item in enumerate(qa_mapping):
            source_pages = qa_item.get("source_pages", [])
            # Get the question number for this QA item (for matching)
            qa_q_num = qa_item.get("question_number")
            # Normalize to string for comparison
            qa_q_num_str = str(qa_q_num).strip() if qa_q_num is not None else ""

            matched_diagrams = []
            matched_equations = []
            matched_tables = []
            source_images = []

            for page_num in source_pages:
                page_data = vlm_page_lookup.get(page_num)
                if not page_data:
                    continue

                image_url = page_data.get("image_url", "")
                vlm_page_number = page_data.get("vlm_page_number")

                # Collect source image
                if image_url and image_url not in [si["image_url"] for si in source_images]:
                    source_images.append({
                        "image_url": image_url,
                        "page_number": vlm_page_number,
                    })

                for q_info in page_data.get("questions", []):
                    # ── Question number matching ──
                    vlm_q_num = q_info.get("question_number")
                    vlm_q_num_str = str(vlm_q_num).strip() if vlm_q_num is not None else ""

                    # Only match if question numbers align
                    # Skip if VLM has a question number AND it doesn't match ours
                    if vlm_q_num_str and qa_q_num_str and vlm_q_num_str != qa_q_num_str:
                        continue

                    # Diagrams
                    if q_info.get("has_diagram", False):
                        matched_diagrams.append({
                            "image_url": image_url,
                            "page_number": vlm_page_number,
                            "diagram_description": q_info.get("diagram_description", ""),
                            "question_number": vlm_q_num_str,
                        })

                    # Equations
                    if q_info.get("has_equation", False) or q_info.get("equations", []):
                        equations_list = q_info.get("equations", [])
                        matched_equations.append({
                            "image_url": image_url,
                            "page_number": vlm_page_number,
                            "equations": equations_list,
                            "equation_description": (
                                "; ".join(str(e) for e in equations_list) if equations_list else ""
                            ),
                        })

                    # Tables
                    if q_info.get("has_table", False):
                        table_data = q_info.get("table_data")
                        matched_tables.append({
                            "image_url": image_url,
                            "page_number": vlm_page_number,
                            "table_data": table_data,
                            "table_description": (
                                table_data.get("description", "")
                                if isinstance(table_data, dict)
                                else ""
                            ),
                        })

            total_diagrams += len(matched_diagrams)
            total_equations += len(matched_equations)
            total_tables += len(matched_tables)

            qa_item["matched_diagrams"] = matched_diagrams
            qa_item["matched_equations"] = matched_equations
            qa_item["matched_tables"] = matched_tables
            qa_item["source_images"] = source_images

            # Build visual content summary
            visual_parts = []
            for d in matched_diagrams:
                desc = d.get("diagram_description", "")
                if desc:
                    visual_parts.append(f"[DIAGRAM: {desc}]")
            for eq in matched_equations:
                eq_list = eq.get("equations", [])
                eq_desc = eq.get("equation_description", "")
                if eq_list:
                    visual_parts.append(f"[EQUATION: {'; '.join(str(e) for e in eq_list)}]")
                elif eq_desc:
                    visual_parts.append(f"[EQUATION: {eq_desc}]")
            for t in matched_tables:
                desc = t.get("table_description", "")
                if desc:
                    visual_parts.append(f"[TABLE: {desc}]")

            qa_item["has_visual_content"] = len(visual_parts) > 0
            qa_item["visual_content_summary"] = " ".join(visual_parts) if visual_parts else ""

            if matched_diagrams or matched_equations or matched_tables:
                logger.info(
                    f"QA item {idx + 1}: {len(matched_diagrams)} diagram(s), "
                    f"{len(matched_equations)} equation(s), {len(matched_tables)} table(s) "
                    f"from pages {source_pages}"
                )

        logger.info(
            f"VLM enrichment complete: {total_diagrams} diagrams, "
            f"{total_equations} equations, {total_tables} tables "
            f"across {len(qa_mapping)} QA items"
        )
        return qa_mapping
