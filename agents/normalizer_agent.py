"""
Normalizer Agent (Agent 3 — Orchestrator)
==========================================
Orchestrates the full pipeline:
  1. Invokes QA Mapping Agent → qa_mapping
  2. Invokes VLM Analyzer Agent → enriches qa_mapping with visual content
  3. Normalizes each student answer (fix OCR, preserve student's original content)

GUARDRAILS:
  - Never correct the student's logic or approach
  - Only fix obvious OCR errors and formatting issues
  - Preserve the student's original thinking and problem-solving method
  - NEVER add content from the reference answer

Mirrors: Normalizer_service.py
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional

import openai

from strands import Agent

from config import Config
from models import get_normalizer_model
from agents.qa_mapping_agent import QAMappingAgent
from agents.vlm_analyzer_agent import VLMAnalyzerAgent
from agents.question_analyzer_agent import QuestionAnalyzerAgent
from tools.api_tools import (
    fetch_qa_mapping_json,
    update_normalized_json,
    send_webhook,
)

logger = logging.getLogger(__name__)


class NormalizerAgent:
    """
    Agent 3 — Normalizer (Orchestrator).

    Can run in two modes:
      A) Full pipeline: QA Map → VLM Analyze → Normalize
      B) Normalize-only: fetch existing QA mapping from API → Normalize

    The normalization step uses GPT to fix OCR artifacts in student answers
    without adding any extra content.
    """

    def __init__(self):
        # Strands Agent for normalization LLM calls
        self.normalizer_agent = Agent(
            model=get_normalizer_model(),
            system_prompt=(
                "You are a strict OCR error corrector. Your ONLY job is to fix "
                "scanning artifacts (garbled characters, broken words, missing "
                "spaces, merged lines) in the student's answer text. "
                "FORMATTING: Use Unicode subscripts (₀₁₂₃₄₅₆₇₈₉) for chemical "
                "formulas like H₂O, CO₂. Use Unicode superscripts (⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻) "
                "for ionic charges like Fe²⁺, SO₄²⁻. "
                "RULES: 1) NEVER add content the student did not write. "
                "2) NEVER complete partial answers. 3) NEVER add titles, headings, "
                "labels, or preambles. 4) NEVER correct spelling, grammar, logic, "
                "or factual errors — only fix OCR garbling. 5) Start directly "
                "with the student's first word. 6) If your output is significantly "
                "longer than the input, you are adding content — stop and output "
                "the input as-is instead."
            ),
            tools=[],
        )
        # Strands Agent for relevance checking
        self.relevance_agent = Agent(
            model=get_normalizer_model(),
            system_prompt=(
                "You verify whether extracted text is relevant to a question. "
                "Reply with ONLY 'YES' or 'NO'. YES means the text is an "
                "attempt to answer the question (even if wrong or partial). "
                "NO means the text is completely unrelated — it's from a "
                "different question or topic entirely."
            ),
            tools=[],
        )
        self.model = Config.NORMALIZER_MODEL
        self.temperature = Config.NORMALIZER_TEMPERATURE
        self.max_tokens = Config.NORMALIZER_MAX_TOKENS

        # Raw OpenAI client for direct API calls (avoids Strands agent loop overhead)
        self.openai_client = openai.OpenAI(api_key=Config.OPENAI_API_KEY)

        # Sub-agents
        self.qa_agent = QAMappingAgent()
        self.vlm_agent = VLMAnalyzerAgent()
        self.question_analyzer = QuestionAnalyzerAgent()

        logger.info(
            f"NormalizerAgent initialized (Strands, model={self.model}, "
            f"qa_model={self.qa_agent.model}, "
            f"embedding={self.qa_agent.embedding_model}, "
            f"question_analyzer=active)"
        )

    # ------------------------------------------------------------------
    # Public API — Full pipeline
    # ------------------------------------------------------------------

    def run_full_pipeline(
        self,
        sid: str,
        question_paper_uuid: str,
        subid: str,
        roll_no: str,
        auto_update: bool = False,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Full pipeline: QA Mapping → VLM Analysis → Normalization.

        Args:
            sid, question_paper_uuid, subid, roll_no: Student identifiers.
            auto_update: If True, push normalized JSON back to Django API.
            top_k: Number of top matching chunks per question.

        Returns:
            Dict with success status, normalized data, and metadata.
        """
        logger.info(
            f"Starting full pipeline for roll={roll_no}, uuid={question_paper_uuid}"
        )

        # Override top_k on the QA agent
        self.qa_agent.top_k = top_k

        # ── Step 1: VLM Analysis (fetch VLM data first for QA agent context) ──
        logger.info("Step 1/3: Running VLM Analyzer Agent...")
        vlm_result = self.vlm_agent.run(
            sid, question_paper_uuid, subid, roll_no
        )
        vlm_page_lookup = vlm_result.get("vlm_page_lookup")
        vlm_data = vlm_result.get("vlm_data")
        if vlm_page_lookup:
            logger.info(f"VLM data available: {len(vlm_page_lookup)} pages")
        else:
            logger.warning("VLM data unavailable — proceeding with OCR only")

        # ── Step 2: Analyze Questions (classify types + generate search hints) ──
        logger.info("Step 2/4: Running Question Analyzer Agent...")
        from tools.api_tools import fetch_reference_questions
        ref_result = fetch_reference_questions(question_paper_uuid)
        if not ref_result["success"]:
            return {
                "success": False,
                "error": ref_result["error"],
                "stage": "fetch_references",
            }

        analyzed_refs = self.question_analyzer.analyze_questions(ref_result["data"])
        logger.info(f"Analyzed {len(analyzed_refs)} questions with type/search hints")

        # ── Step 3: QA Mapping (with VLM context + question type hints) ──
        logger.info("Step 3/4: Running QA Mapping Agent...")
        qa_result = self.qa_agent.run(
            sid, question_paper_uuid, subid, roll_no,
            vlm_page_lookup=vlm_page_lookup,
            analyzed_references=analyzed_refs,
        )

        if not qa_result["success"]:
            return {
                "success": False,
                "error": qa_result.get("error"),
                "stage": qa_result.get("stage", "qa_mapping"),
            }

        qa_mapping = qa_result["qa_mapping"]
        logger.info(
            f"QA Mapping complete: {qa_result['total_questions']} questions, "
            f"{qa_result['successful_extractions']} successful"
        )

        # ── Enrich QA with VLM metadata (diagrams, equations, tables) ──
        if vlm_page_lookup:
            qa_mapping = self.vlm_agent._enrich_qa_mapping(qa_mapping, vlm_page_lookup)

        # ── Step 3.5: Validate missing answers ──
        # For questions marked NO_ANSWER_FOUND, do a targeted LLM search
        # through all OCR pages to recover missed small answers.
        from tools.api_tools import fetch_ocr_data, fetch_chunk_data
        ocr_result = fetch_ocr_data(sid, question_paper_uuid, subid, roll_no)
        all_ocr_text = ""
        if ocr_result["success"]:
            all_ocr_text = self._build_all_pages_text(ocr_result["data"])
        # Also include chunk text as supplemental search source
        chunk_result = fetch_chunk_data(sid, question_paper_uuid, subid, roll_no)
        chunk_text = ""
        if chunk_result["success"]:
            for ch in chunk_result["data"].get("chunks", []):
                chunk_text += ch.get("text", "") + "\n"

        search_text = all_ocr_text or chunk_text
        if search_text.strip():
            qa_mapping = self._validate_missing_answers(
                qa_mapping, search_text, vlm_page_lookup
            )

        # ── Step 4: Normalize ──
        logger.info("Step 4/4: Normalizing student answers...")
        normalized_data = self._normalize_all(qa_mapping, vlm_data)

        # ── Always save normalized data to DB ──
        update_result = update_normalized_json(
            sid, question_paper_uuid, subid, roll_no, normalized_data
        )
        logger.info(f"Normalized data DB save: {update_result}")

        # ── Step 5: Diagram Matching (semantic, non-intrusive) ──
        from tools.api_tools import fetch_diagram_detection_json
        # Pass page numbers from VLM data so we query only pages that exist
        page_numbers = None
        if vlm_data and "pages" in vlm_data:
            page_numbers = [
                p["page_number"]
                for p in vlm_data["pages"]
                if isinstance(p.get("page_number"), int)
            ]
        diag_result = fetch_diagram_detection_json(
            sid, question_paper_uuid, subid, roll_no, page_numbers=page_numbers
        )
        if diag_result["success"]:
            diag_data = diag_result["data"]
            diagram_list = diag_data.get("diagrams", [])
            if diagram_list:
                logger.info(
                    f"Step 5: Matching {len(diagram_list)} diagrams to questions..."
                )
                normalized_data = self._match_diagrams_to_questions(
                    normalized_data, diagram_list
                )
                # Re-save with diagram URLs attached
                update_result = update_normalized_json(
                    sid, question_paper_uuid, subid, roll_no, normalized_data
                )
                logger.info(f"Diagram-enriched data DB save: {update_result}")
        else:
            logger.info(
                f"No diagram detection data available: {diag_result.get('error')}"
            )

        # ── Optionally send webhook notification ──
        if auto_update:
            webhook_payload = {
                "data": {
                    "sid": sid,
                    "roll_no": roll_no,
                    "question_paper_uuid": question_paper_uuid,
                    "subid": subid,
                    "qa_mapping": normalized_data,
                    "total_questions_processed": len(normalized_data),
                    "processing_timestamp": datetime.now().isoformat(),
                }
            }
            webhook_result = send_webhook(
                Config.QA_WEBHOOK_URL, webhook_payload, Config.WEBHOOK_MAX_RETRIES
            )
            logger.info(f"Webhook: {webhook_result}")

        questions_normalized = sum(
            1 for q in normalized_data
            if q.get("student_answer")
            and q["student_answer"].strip()
            and q["student_answer"] != "NO_ANSWER_FOUND"
        )

        return {
            "success": True,
            "data": {
                "normalized_json": normalized_data,
                "total_questions": len(normalized_data),
                "questions_normalized": questions_normalized,
            },
            "update_result": update_result,
        }

    # ------------------------------------------------------------------
    # Public API — Normalize-only (from existing QA mapping)
    # ------------------------------------------------------------------

    def run_normalize_only(
        self,
        sid: str,
        question_paper_uuid: str,
        subid: str,
        roll_no: str,
        auto_update: bool = False,
    ) -> Dict[str, Any]:
        """
        Normalize-only mode: fetch existing QA mapping, normalize, optionally update.

        Mirrors NormalizerService.normalize_and_update
        """
        logger.info(
            f"Starting normalize-only for roll={roll_no}, uuid={question_paper_uuid}"
        )

        # Fetch existing QA mapping
        qa_result = fetch_qa_mapping_json(sid, question_paper_uuid, subid, roll_no)
        if not qa_result["success"]:
            return {
                "success": False,
                "error": qa_result.get("error"),
                "stage": "fetch_qa",
            }

        qa_mapping = qa_result["data"]

        # Fetch VLM data for context
        vlm_result = self.vlm_agent.run(sid, question_paper_uuid, subid, roll_no)
        vlm_data = vlm_result.get("vlm_data")

        # Normalize
        normalized_data = self._normalize_all(qa_mapping, vlm_data)

        # ── Always save normalized data to DB ──
        update_result = update_normalized_json(
            sid, question_paper_uuid, subid, roll_no, normalized_data
        )
        logger.info(f"Normalized data DB save: {update_result}")

        questions_normalized = sum(
            1 for q in normalized_data
            if q.get("student_answer")
            and q["student_answer"].strip()
            and q["student_answer"] != "NO_ANSWER_FOUND"
        )

        return {
            "success": True,
            "data": {
                "normalized_json": normalized_data,
                "total_questions": len(normalized_data),
                "questions_normalized": questions_normalized,
            },
            "update_result": update_result,
        }

    # ------------------------------------------------------------------
    # Ambiguity detection
    # ------------------------------------------------------------------

    @staticmethod
    def _is_ambiguous(student_answer: str) -> bool:
        """
        Detect if an OCR answer is ambiguous / suspiciously garbled.

        Returns True when the answer is likely garbled OCR output,
        meaning we should prioritise the VLM handwritten content instead.

        Does NOT flag valid short answers (MCQ choices, True/False,
        one-word answers, short phrases) as ambiguous.

        Triggers:
          - High ratio of non-alphanumeric characters (garbled OCR)
          - Very short AND looks garbled (not a valid short answer)
        """
        if not student_answer:
            return True

        text = student_answer.strip()
        word_count = len(text.split())
        char_count = len(text)

        # Check if this looks like a valid short answer (MCQ, T/F, one-word)
        # These should NOT be treated as ambiguous
        if word_count <= 5:
            import re
            # MCQ-style: single letter, option label, or short option text
            if re.match(r'^\(?[a-dA-D1-4]\)?[.\)]?\s*.*$', text):
                return False
            # True/False
            if text.lower() in ('true', 'false', 't', 'f', 'yes', 'no'):
                return False
            # Single word/number that looks clean (not garbled)
            alnum = sum(1 for c in text if c.isalnum() or c.isspace())
            if char_count > 0 and (alnum / char_count) >= 0.7:
                return False

        # High ratio of non-alphanumeric = garbled OCR
        alnum = sum(1 for c in text if c.isalnum() or c.isspace())
        if char_count > 0 and (alnum / char_count) < 0.5:
            return True

        return False

    # ------------------------------------------------------------------
    # Validation pass — recover missed small answers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_all_pages_text(ocr_pages: List[Dict]) -> str:
        """Concatenate all OCR page text into a single searchable string."""
        parts = []
        for page in ocr_pages:
            pn = page.get("page_number", "?")
            ft = page.get("full_text", "")
            if ft and ft.strip():
                parts.append(f"--- PAGE {pn} ---\n{ft.strip()}")
        return "\n\n".join(parts)

    def _validate_missing_answers(
        self,
        qa_mapping: List[Dict],
        all_ocr_text: str,
        vlm_page_lookup: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Validation pass: re-examine questions marked NO_ANSWER_FOUND.

        For short-answer question types (MCQ, true/false, one-word, fill-blank,
        short-answer, definition), use a targeted LLM search across ALL raw
        OCR text to find answers that embedding/spatial analysis missed.

        This catches cases where:
          - The student's answer is just a single letter ("A", "b")
          - The answer is very short ("True", "42", "mitosis")
          - Spatial segmentation didn't capture the answer region
          - Embedding similarity was too low for short text
        """
        MISSED_MARKERS = {"NO_ANSWER_FOUND", "NO_CHUNKS_FOUND", "EMPTY_CHUNKS",
                         "GENERATION_ERROR", "PARSING_ERROR", "INVALID_RESPONSE_STRUCTURE"}

        candidates = []
        for idx, item in enumerate(qa_mapping):
            answer = item.get("student_answer", "")
            if answer in MISSED_MARKERS:
                candidates.append((idx, item))

        if not candidates:
            return qa_mapping

        logger.info(
            f"Validation pass: {len(candidates)} missed questions to re-examine "
            f"(types: {[c[1].get('question_type') for c in candidates]})"
        )

        # Build VLM context summary if available
        vlm_summary = ""
        if vlm_page_lookup:
            vlm_parts = []
            for pg, data in sorted(vlm_page_lookup.items()):
                desc = data.get("description", "")
                if desc and desc.strip():
                    vlm_parts.append(f"Page {pg}: {desc[:200]}")
            if vlm_parts:
                vlm_summary = "\nVISUAL ANALYSIS:\n" + "\n".join(vlm_parts[:10])

        recovered = 0
        workers = min(Config.PARALLEL_WORKERS, len(candidates))
        logger.info(f"Validation pass: using {workers} parallel workers")

        def _validate_one(idx_item):
            idx, item = idx_item
            question = item.get("question", "")
            ref_answer = item.get("reference_answer", "")
            q_type = item.get("question_type", "")
            q_num = item.get("question_number", idx + 1)
            try:
                found_answer = self._targeted_answer_search(
                    question=question,
                    reference_answer=ref_answer,
                    question_type=q_type,
                    question_number=q_num,
                    all_ocr_text=all_ocr_text,
                    vlm_summary=vlm_summary,
                )
                return (idx, q_num, found_answer, item.get("student_answer", ""))
            except Exception as e:
                logger.error(f"Q{q_num}: Validation pass error: {e}")
                return (idx, q_num, None, None)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_validate_one, candidates))

        for idx, q_num, found_answer, prev_answer in results:
            if found_answer and found_answer != "NOT_FOUND":
                logger.info(
                    f"Q{q_num}: Validation recovered answer: "
                    f"'{found_answer[:80]}' (was {prev_answer})"
                )
                qa_mapping[idx]["student_answer"] = found_answer
                qa_mapping[idx]["validation_recovered"] = True
                recovered += 1
            elif found_answer is not None:
                logger.info(f"Q{q_num}: Validation pass confirmed no answer found")

        logger.info(
            f"Validation pass complete: recovered {recovered}/{len(candidates)} answers"
        )
        return qa_mapping

    def _targeted_answer_search(
        self,
        question: str,
        reference_answer: str,
        question_type: str,
        question_number: Any,
        all_ocr_text: str,
        vlm_summary: str = "",
    ) -> str:
        """
        Use LLM to do a targeted search for a specific question's answer
        across all raw OCR text.

        Returns the found answer text, or "NOT_FOUND" if nothing found.
        """
        # Build type-specific search guidance
        type_guidance = {
            "mcq": (
                "The answer is likely a SINGLE LETTER (a, b, c, d) or option text. "
                "Look near question {qn} for any circled/marked/written option letter. "
                "Even a standalone 'A', 'B', 'C', 'D' or '(a)', '(b)' counts."
            ),
            "true_false": (
                "The answer is 'True' or 'False' (or T/F). "
                "Look near question {qn} for these words."
            ),
            "fill_blank": (
                "The answer is a single word or short phrase that fills a blank. "
                "Look near question {qn} for a handwritten word or phrase."
            ),
            "one_word": (
                "The answer is a single word, name, number, or very short phrase. "
                "Look near question {qn}."
            ),
            "short_answer": (
                "The answer is 1-3 sentences. "
                "Look near question {qn} for any written text."
            ),
            "definition": (
                "The answer is a brief definition, usually 1-2 sentences. "
                "Look near question {qn} for text starting with a term or 'It is...'"
            ),
        }
        guidance = type_guidance.get(question_type, "").format(qn=question_number)

        # Instead of naively truncating from the start (which misses later pages),
        # find the question number in the text and extract a window around it.
        import re as _re
        q_num_str = str(question_number)
        # Search for question number patterns like "3)", "Q3", "3.", "Question 3"
        patterns = [
            _re.escape(q_num_str) + r'\s*[\)\.:]',
            r'Q\s*' + _re.escape(q_num_str) + r'\b',
            r'Question\s*' + _re.escape(q_num_str) + r'\b',
        ]
        q_pos = -1
        for pat in patterns:
            match = _re.search(pat, all_ocr_text, _re.IGNORECASE)
            if match:
                q_pos = match.start()
                break

        if q_pos >= 0:
            # Extract a ±4000 char window centered on the question number
            window_start = max(0, q_pos - 2000)
            window_end = min(len(all_ocr_text), q_pos + 10000)
            ocr_snippet = all_ocr_text[window_start:window_end]
        else:
            # Fallback: use up to 12000 chars from the start
            ocr_snippet = all_ocr_text[:12000]

        prompt = f"""You are searching a student's answer sheet for their answer to a specific question.

QUESTION {question_number}: {question}
Expected answer type: {question_type}
Reference answer (for context): {reference_answer[:200]}

{guidance}

STUDENT'S FULL ANSWER SHEET TEXT:
{ocr_snippet}
{vlm_summary}

TASK: Find the student's answer to Question {question_number} in the text above.

RULES:
- Look for text written NEAR question {question_number} (it may appear before or after the question text)
- Even a single letter, word, or short phrase counts as a valid answer
- The answer might be on any page
- For MCQs, look for circled/marked options or standalone letters (a/b/c/d)
- If you can find ANY text that appears to be the student's attempt at answering, return it
- If you genuinely cannot find any answer, return exactly: NOT_FOUND

Return ONLY the student's answer text (no explanation, no quotes, no labels). If not found, return: NOT_FOUND"""

        try:
            # Use direct OpenAI API call for reliability — avoids Strands agent
            # loop overhead and GPT-5 max_tokens issues.
            response = self.openai_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are searching a student's answer sheet for their answer. "
                            "Return ONLY the student's answer text. If not found, return: NOT_FOUND. "
                            "Even single words, letters, or short phrases are valid answers."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_completion_tokens=2000,
                temperature=0,
            )
            raw = response.choices[0].message.content or ""
            answer = raw.strip().strip('"').strip("'").strip()

            # Validate — don't accept garbage
            if not answer or len(answer) > 2000:
                return "NOT_FOUND"

            # Check for LLM refusal patterns
            refusal_patterns = [
                "not_found", "no answer", "cannot find", "unable to find",
                "i cannot", "i could not", "there is no", "no response",
                "the student did not", "not present", "not available",
            ]
            if answer.lower().replace(" ", "_") == "not_found":
                return "NOT_FOUND"
            if any(p in answer.lower() for p in refusal_patterns) and len(answer) < 50:
                return "NOT_FOUND"

            return answer

        except Exception as e:
            logger.error(f"Targeted answer search error: {e}")
            return "NOT_FOUND"

    # ------------------------------------------------------------------
    # Core normalization logic
    # ------------------------------------------------------------------

    def _normalize_all(
        self,
        qa_data: List[Dict],
        vlm_data: Optional[Dict] = None,
    ) -> List[Dict]:
        """Normalize all student answers in the QA mapping."""
        total = len(qa_data)
        workers = min(Config.PARALLEL_WORKERS, total)
        logger.info(
            f"Normalizing {total} questions with {workers} parallel workers "
            f"(VLM data: {'yes' if vlm_data else 'no'})"
        )

        def _normalize_one(idx_item):
            """Normalize a single question — thread-safe."""
            idx, item = idx_item
            processed_item = item.copy()

            student_answer = item.get("student_answer", "")
            if (
                not student_answer
                or not student_answer.strip()
                or student_answer == "NO_ANSWER_FOUND"
            ):
                return (idx, processed_item)

            # ── Ambiguity check ──
            is_ambiguous = self._is_ambiguous(student_answer)

            # Build VLM context from source pages
            vlm_context = ""
            if vlm_data:
                source_pages = item.get("source_pages", [])

                if is_ambiguous:
                    all_pages = [p.get("page_number") for p in vlm_data.get("pages", [])]
                    vlm_context = VLMAnalyzerAgent.build_vlm_context_for_question(
                        all_pages, vlm_data
                    )
                    logger.info(
                        f"Q{idx}: ⚠️  AMBIGUOUS OCR ({len(student_answer.split())} words, "
                        f"{len(student_answer)} chars) → using ALL-page VLM context "
                        f"({len(vlm_context)} chars)"
                    )
                else:
                    vlm_context = VLMAnalyzerAgent.build_vlm_context_for_question(
                        source_pages, vlm_data
                    )
                    if vlm_context:
                        logger.debug(
                            f"Q{idx}: VLM context ({len(vlm_context)} chars) "
                            f"from pages {source_pages}"
                        )

            # Extract diagram info
            diagrams = item.get("diagrams", []) or item.get("matched_diagrams", [])

            # ── Filter diagrams to only the question's spatial pages ──
            spatial_pages = item.get("spatial_pages", [])
            if spatial_pages and diagrams:
                diagrams = [
                    d for d in diagrams
                    if d.get("page_number") in spatial_pages
                ]

            # ── Deterministically append diagram descriptions to student answer ──
            if diagrams:
                diagram_parts = []
                for d in diagrams:
                    desc = (
                        d.get("description", "")
                        or d.get("diagram_description", "")
                    )
                    if desc and desc.strip():
                        diagram_parts.append(f"[Diagram Description]: {desc.strip()}")
                if diagram_parts:
                    if "[Diagram Description]" not in student_answer:
                        student_answer = (
                            student_answer.rstrip()
                            + "\n\n"
                            + "\n\n".join(diagram_parts)
                        )
                        logger.info(
                            f"Q{idx}: Injected {len(diagram_parts)} diagram description(s) "
                            f"into student answer"
                        )

            # Normalize (VLM-primary mode when ambiguous)
            normalized = self._normalize_single(
                question=item.get("question", ""),
                student_answer=student_answer,
                diagrams=diagrams,
                vlm_context=vlm_context,
                vlm_primary=is_ambiguous and bool(vlm_context),
            )

            # ── Answer relevance check ──
            has_spatial_backing = bool(item.get("spatial_pages"))
            if (
                not has_spatial_backing
                and normalized
                and normalized not in ("NO_ANSWER_FOUND", "NO_CHUNKS_FOUND", "EMPTY_CHUNKS")
            ):
                is_relevant = self._check_answer_relevance(
                    question=item.get("question", ""),
                    student_answer=normalized,
                )
                if not is_relevant:
                    logger.info(
                        f"Q{idx}: Answer relevance check FAILED (no spatial backing) "
                        f"— marking NO_ANSWER_FOUND"
                    )
                    normalized = "NO_ANSWER_FOUND"

            processed_item["student_answer"] = normalized
            return (idx, processed_item)

        # Run all normalizations in parallel
        items_with_idx = list(enumerate(qa_data, 1))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_normalize_one, items_with_idx))

        # Sort by original index and extract processed items
        results.sort(key=lambda x: x[0])
        processed = [item for _, item in results]

        logger.info(f"Normalization complete for {total} questions")
        return processed

    def _normalize_single(
        self,
        question: str,
        student_answer: str,
        diagrams: Optional[List[Dict]] = None,
        vlm_context: str = "",
        vlm_primary: bool = False,
    ) -> str:
        """
        Normalize a single student answer.
        Fixes OCR errors while preserving the student's original content.
        Does NOT add any extra content or formatting.
        """
        if not student_answer or not student_answer.strip() or student_answer == "NO_ANSWER_FOUND":
            return student_answer

        # Build diagram context
        diagram_context = ""
        if diagrams and len(diagrams) > 0:
            diagram_context = "\n\nDiagram Information (Student's Visual Work):\n"
            diagram_context += "The student has drawn the following diagrams/figures that may help you understand their work:\n"
            for i, diagram in enumerate(diagrams, 1):
                diagram_context += f"\nDiagram {i}:\n"
                desc = diagram.get("description", "") or diagram.get("diagram_description", "No description available")
                diagram_context += f"  - Description: {desc}\n"
                if "page_number" in diagram:
                    diagram_context += f"  - Page: {diagram['page_number']}\n"
                if "question_number" in diagram:
                    diagram_context += f"  - Related to Question: {diagram['question_number']}\n"
            diagram_context += "\nUse this diagram information to better understand the student's handwritten work and fix OCR errors accordingly.\n"

        # Build VLM section — with different emphasis based on vlm_primary flag
        vlm_section = ""
        if vlm_context and vlm_context.strip():
            if vlm_primary:
                vlm_section = f"""\n\nVision Model Output (the OCR text above may be garbled — use this to decode it):
{vlm_context}

The OCR text above may be garbled. Use the Vision Model output to understand what
the student actually wrote. Replace garbled characters/words with the VLM version.
Do NOT add any sentences or content that isn't present in either the OCR or VLM text."""
            else:
                vlm_section = f"""\n\nVision Model Output (use this to decode garbled OCR characters):
{vlm_context}

Use the Vision Model output ONLY to decode garbled characters or broken words in the OCR text.
Do NOT add new sentences or content from the VLM that aren't reflected in the OCR."""



        # ── The normalization prompt — focused purely on OCR error correction ──
        prompt = f"""You are an OCR error corrector. Your ONLY job is to fix scanning/OCR artifacts in the student's answer.

RULES (follow strictly):
1. Fix garbled characters, broken words, missing spaces, and merged lines
2. Fix obvious character substitutions from scanning (e.g. 'rn' misread as 'm', '0' misread as 'O', 'l' misread as '1')
3. Output ONLY what the student wrote — NOTHING MORE, NOTHING LESS
4. NEVER add content, sentences, steps, or explanations the student did not write
5. NEVER complete partial or incomplete answers
6. NEVER correct the student's spelling, grammar, logic, or factual mistakes
7. NEVER add titles, headings, labels, or preambles ("Answer:", "Solution:", etc.)
8. NEVER rewrite or rephrase — keep the student's exact wording
9. If the student wrote 3 sentences, output exactly 3 sentences
10. If the student's answer is short (even 1 word), output it short — DO NOT expand it
11. Remove any lines saying "powered by transpoze", "vedya", or similar watermarks
12. Remove stray page numbers (e.g. isolated "3" or "Page 5" not part of the answer)
13. WHEN IN DOUBT: leave the text exactly as-is
14. PRESERVE any [Diagram Description] blocks exactly as they are — these describe diagrams the student drew and are part of their answer

FORMATTING RULES:
- PRESERVE paragraph breaks — if there are logical paragraph separations in the input, keep them
- PRESERVE numbered lists — if the student used "1.", "2.", "(a)", "(b)", etc., keep each item on its own line
- PRESERVE sub-points and bullet points on separate lines
- Do NOT merge everything into one giant paragraph
- For chemistry formulas, use Unicode subscripts and superscripts:
  - Subscripts for molecular formulas: H₂O, CO₂, C₆H₁₂O₆, NaCl, XeF₄
  - Superscripts for ionic charges: Fe²⁺, Cu²⁺, SO₄²⁻, Cl⁻
  - Use Unicode characters: ₀₁₂₃₄₅₆₇₈₉ for subscripts, ⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ for superscripts

The question below is provided ONLY so you understand the subject context (e.g. is this math, science, history).
Do NOT use the question to infer what the student "should have written".

Question (context only): {question}

Student's Raw Answer (fix OCR errors in this):
{student_answer}
{vlm_section}
{diagram_context}
Output the corrected student answer. Add ZERO extra content. Preserve the student's original paragraph structure."""

        try:
            result = self.normalizer_agent(prompt)

            # Extract text from Strands agent response
            raw = ""
            if hasattr(result, 'message') and result.message:
                content = result.message.get('content', [])
                for block in content:
                    if isinstance(block, dict) and block.get('text'):
                        raw += block['text']
            if not raw:
                raw = str(result).strip()

            normalized = self._clean_llm_response(raw)
            normalized = self._post_process_formatting(normalized)

            if not normalized and student_answer:
                logger.warning("Normalization returned empty — falling back to original")
                return student_answer

            # ── Length guard with LLM retry ──
            input_words = len(student_answer.split())
            output_words = len(normalized.split())
            if input_words > 0 and output_words > input_words * 2:
                logger.warning(
                    f"Length guard triggered: input={input_words} words, "
                    f"output={output_words} words — retrying with stricter prompt"
                )
                normalized = self._retry_with_length_constraint(
                    student_answer, normalized, input_words, question,
                )

            return normalized

        except Exception as e:
            logger.error(f"Normalization error: {e}")
            return student_answer  # Safe fallback

    # ------------------------------------------------------------------
    # Length guard retry
    # ------------------------------------------------------------------

    def _retry_with_length_constraint(
        self,
        original_answer: str,
        bloated_output: str,
        original_word_count: int,
        question: str,
    ) -> str:
        """
        When the length guard triggers, retry with a stricter prompt that
        tells the LLM to restructure without adding content.
        """
        try:
            retry_prompt = f"""Your previous OCR correction was too long. You added extra content that the student did NOT write.

ORIGINAL student answer ({original_word_count} words):
{original_answer}

Your previous output ({len(bloated_output.split())} words):
{bloated_output}

TASK: Rewrite your output to ONLY contain what the student actually wrote.
- Remove any sentences, explanations, or content you added
- Keep ONLY the OCR-corrected version of the student's original text
- Your output should be approximately {original_word_count} words (similar to the original)
- Use Unicode subscripts/superscripts for chemistry formulas (H₂O, CO₂, Fe²⁺)
- Format tables as markdown pipe tables if present
- Do NOT add anything the student did not write

Question (context only): {question}

Output ONLY the corrected student answer with no extra content:"""

            result = self.normalizer_agent(retry_prompt)

            # Extract text from Strands agent response
            raw = ""
            if hasattr(result, 'message') and result.message:
                content = result.message.get('content', [])
                for block in content:
                    if isinstance(block, dict) and block.get('text'):
                        raw += block['text']
            if not raw:
                raw = str(result).strip()

            retried = self._clean_llm_response(raw)
            retried = self._post_process_formatting(retried)

            if not retried:
                logger.warning("Length guard retry returned empty — using original")
                return original_answer

            retry_words = len(retried.split())
            if retry_words > original_word_count * 2:
                logger.warning(
                    f"Length guard retry still too long ({retry_words} words) "
                    f"— falling back to original"
                )
                return original_answer

            logger.info(
                f"Length guard retry succeeded: {retry_words} words "
                f"(original: {original_word_count})"
            )
            return retried

        except Exception as e:
            logger.error(f"Length guard retry error: {e}")
            return original_answer

    # ------------------------------------------------------------------
    # Answer relevance check
    # ------------------------------------------------------------------

    def _check_answer_relevance(
        self,
        question: str,
        student_answer: str,
    ) -> bool:
        """
        Ask the LLM to verify whether the extracted text actually answers
        the given question. Returns True if relevant, False if it's
        unrelated content (e.g. from another question).
        """
        if not question or not student_answer:
            return True  # Skip check if missing data

        # Skip check for very short sentinel values
        if student_answer in ("NO_ANSWER_FOUND", "NO_CHUNKS_FOUND", "EMPTY_CHUNKS", "NO_EMBEDDING"):
            return True

        # For very short answers (≤5 words), skip relevance check entirely
        # — these are likely MCQ/one-word answers that the LLM might falsely reject
        word_count = len(student_answer.strip().split())
        if word_count <= 5:
            logger.info(f"Answer relevance check: SKIPPED (short answer, {word_count} words)")
            return True

        try:
            check_prompt = f"""You are verifying whether a student's extracted answer is actually relevant to the given question.

Question: {question}

Extracted Answer: {student_answer}

TASK: Does this extracted text appear to be the student's attempt at answering the above question?

Consider:
- The answer does NOT need to be correct — just relevant to the question's topic
- A partial or incomplete answer is still relevant
- If the text discusses a completely DIFFERENT topic/question, it is NOT relevant
- If the text contains content from a different subject area entirely, it is NOT relevant

Reply with ONLY one word: YES or NO"""

            # Direct OpenAI API call for reliability
            response = self.openai_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You verify whether extracted text is relevant to a question. "
                            "Reply with ONLY 'YES' or 'NO'. YES means the text is an "
                            "attempt to answer the question (even if wrong or partial). "
                            "NO means the text is completely unrelated."
                        ),
                    },
                    {"role": "user", "content": check_prompt},
                ],
                max_completion_tokens=10,
                temperature=0,
            )
            raw = (response.choices[0].message.content or "").strip().upper()
            is_relevant = raw.startswith("YES")

            logger.info(
                f"Answer relevance check: '{raw}' → "
                f"{'RELEVANT' if is_relevant else 'NOT RELEVANT'}"
            )
            return is_relevant

        except Exception as e:
            logger.error(f"Answer relevance check error: {e}")
            return True  # On error, assume relevant (safe fallback)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_llm_response(text: str) -> str:
        """Strip <think> tags and other LLM noise from the response."""
        if not text:
            return ""
        # Remove <think>...</think> blocks
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        # Remove markdown code fences
        text = re.sub(r"^```[a-zA-Z]*\n", "", text)
        text = re.sub(r"\n```$", "", text)
        return text.strip()

    @staticmethod
    def _post_process_formatting(text: str) -> str:
        """
        Clean up normalizer output:
        - Remove noise (watermarks, stray page numbers, headers)
        - Preserve paragraph breaks and list structure
        - Collapse excessive whitespace
        """
        if not text:
            return ""

        lines = text.split("\n")
        cleaned_lines = []

        # Noise patterns to strip
        noise_patterns = re.compile(
            r'^\s*'
            r'(?:'
            r'powered\s+by\s+transpoze|'
            r'vedya|'
            r'page\s*\d+|'
            r'\d+\s*$'
            r')\s*$',
            re.IGNORECASE,
        )

        for line in lines:
            stripped = line.strip()

            # Skip pure noise lines
            if noise_patterns.match(stripped):
                continue

            # Skip empty lines that are just whitespace
            if not stripped:
                # Preserve intentional paragraph breaks (max 1 blank line)
                if cleaned_lines and cleaned_lines[-1] != "":
                    cleaned_lines.append("")
                continue

            cleaned_lines.append(stripped)

        # Remove trailing blank lines
        while cleaned_lines and cleaned_lines[-1] == "":
            cleaned_lines.pop()

        # Remove leading blank lines
        while cleaned_lines and cleaned_lines[0] == "":
            cleaned_lines.pop(0)

        return "\n".join(cleaned_lines)

    # ------------------------------------------------------------------
    # Diagram → Question semantic matching
    # ------------------------------------------------------------------

    def _match_diagrams_to_questions(
        self,
        normalized_data: List[Dict],
        diagram_list: List[Dict],
    ) -> List[Dict]:
        """
        Match detected diagrams to questions using embedding cosine similarity
        between diagram descriptions and question text.

        Attaches 'matched_diagrams' list to each question in normalized_data.
        """
        import numpy as np

        embedding_model = Config.EMBEDDING_MODEL

        def _get_emb(text: str):
            clean = text.strip()
            if not clean:
                return None
            if len(clean) > 8000:
                clean = clean[:8000]
            try:
                resp = self.openai_client.embeddings.create(
                    input=clean, model=embedding_model
                )
                return [float(x) for x in resp.data[0].embedding]
            except Exception as e:
                logger.warning(f"Embedding error: {e}")
                return None

        def _cosine(a, b):
            a_np, b_np = np.array(a), np.array(b)
            na, nb = np.linalg.norm(a_np), np.linalg.norm(b_np)
            if na == 0 or nb == 0:
                return 0.0
            return float(np.dot(a_np, b_np) / (na * nb))

        # Embed diagram descriptions
        diag_embs = []
        for d in diagram_list:
            desc = d.get("description", "").strip()
            diag_embs.append(_get_emb(desc) if desc else None)

        # Embed question texts
        q_embs = []
        for q in normalized_data:
            q_text = q.get("question", "").strip()
            q_embs.append(_get_emb(q_text) if q_text else None)

        # For each diagram, find best matching question
        question_diagram_map: Dict[int, List[Dict]] = {}

        for d_idx, d in enumerate(diagram_list):
            d_emb = diag_embs[d_idx]
            if d_emb is None:
                continue

            best_q_idx = None
            best_score = -1.0

            for q_idx, q_emb in enumerate(q_embs):
                if q_emb is None:
                    continue
                score = _cosine(d_emb, q_emb)
                if score > best_score:
                    best_score = score
                    best_q_idx = q_idx

            if best_q_idx is not None:
                entry = {
                    "url": d.get("url"),
                    "description": d.get("description"),
                    "page": d.get("page"),
                    "confidence": d.get("confidence"),
                    "match_score": round(best_score, 4),
                }
                question_diagram_map.setdefault(best_q_idx, []).append(entry)
                q_num = normalized_data[best_q_idx].get("question_number", best_q_idx + 1)
                logger.info(
                    f"Diagram {d_idx + 1} ({d.get('page')}) → Q{q_num} "
                    f"(score={best_score:.4f})"
                )

        # Attach matched diagrams to each question
        for q_idx, q in enumerate(normalized_data):
            matched = question_diagram_map.get(q_idx, [])
            q["matched_diagrams"] = matched

        matched_count = sum(1 for q in normalized_data if q.get("matched_diagrams"))
        logger.info(
            f"Diagram matching complete: {matched_count}/{len(normalized_data)} "
            f"questions have diagrams"
        )
        return normalized_data

