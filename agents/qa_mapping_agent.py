"""
QA Mapping Agent (Agent 1)
===========================
Matches student OCR text chunks to reference questions using embedding
similarity, then uses GPT to extract the student's answer for each question.

Mirrors: restructure_service.py  (RestructureService)
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import numpy as np
import openai
from strands import Agent

from config import Config
from models import get_qa_model
from tools.api_tools import fetch_reference_questions, fetch_chunk_data, fetch_vlm_json, fetch_ocr_data

logger = logging.getLogger(__name__)


class QAMappingAgent:
    """
    Agent 1 — QA Mapping.

    Workflow:
      1. Fetch reference questions from Django
      2. Fetch OCR text chunks for a student
      3. Generate embeddings for both
      4. For each reference question, find top-k matching chunks (cosine sim)
      5. Use GPT to extract the student's answer from those chunks
      6. Return the complete qa_mapping list
    """

    def __init__(self):
        # Strands Agent for LLM answer extraction
        self.agent = Agent(
            model=get_qa_model(),
            system_prompt=(
                "You are a precise assistant that extracts student answers "
                "using both OCR text and visual content. Combine all sources "
                "for a complete answer. Always return valid JSON."
            ),
            tools=[],
        )
        # Raw OpenAI client for embeddings (Strands doesn't wrap embeddings)
        self.embedding_client = openai.OpenAI(api_key=Config.OPENAI_API_KEY)
        self.model = Config.QA_MODEL
        self.embedding_model = Config.EMBEDDING_MODEL
        self.temperature = Config.QA_TEMPERATURE
        self.max_tokens = Config.QA_MAX_TOKENS
        self.top_k = Config.QA_TOP_K
        logger.info(
            f"QAMappingAgent initialized (Strands, model={self.model}, "
            f"embedding={self.embedding_model}, top_k={self.top_k})"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        sid: str,
        question_paper_uuid: str,
        subid: str,
        roll_no: str,
        vlm_page_lookup: Optional[Dict] = None,
        analyzed_references: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the complete QA mapping pipeline.

        Args:
            analyzed_references: Optional pre-analyzed reference questions
                (from QuestionAnalyzerAgent) with search_hints and question_type.
                If provided, skip the reference fetch step.

        Returns:
            Dict with 'success', 'qa_mapping', and processing metadata.
        """
        # 1. Fetch or use pre-analyzed reference questions
        if analyzed_references:
            reference_questions = analyzed_references
            logger.info(f"Using {len(reference_questions)} pre-analyzed reference questions")
        else:
            ref_result = fetch_reference_questions(question_paper_uuid)
            if not ref_result["success"]:
                return {"success": False, "error": ref_result["error"], "stage": "fetch_references"}
            reference_questions = ref_result["data"]

        if not reference_questions:
            logger.warning("No reference questions found — returning empty QA mapping")
            return {
                "success": True,
                "qa_mapping": [],
                "total_questions": 0,
                "successful_extractions": 0,
            }

        # 2. Fetch chunk data
        chunk_result = fetch_chunk_data(sid, question_paper_uuid, subid, roll_no)
        if not chunk_result["success"]:
            return {"success": False, "error": chunk_result["error"], "stage": "fetch_chunks"}

        chunks = chunk_result["data"]["chunks"]
        logger.info(f"Loaded {len(reference_questions)} reference questions, {len(chunks)} chunks")

        # 2b. Fetch raw OCR data for spatial analysis (bounding boxes)
        spatial_segments = None
        ocr_result = fetch_ocr_data(sid, question_paper_uuid, subid, roll_no)
        if ocr_result["success"]:
            ocr_pages = ocr_result["data"]
            spatial_segments = self._build_spatial_question_segments(ocr_pages)
            if spatial_segments:
                logger.info(
                    f"Built {len(spatial_segments)} spatial question segments "
                    f"from bounding box data"
                )
            else:
                logger.warning("No spatial segments found — falling back to chunk-only mode")
        else:
            logger.warning(
                f"Raw OCR data unavailable ({ocr_result.get('error', 'unknown')}) — "
                f"falling back to chunk-only mode"
            )

        # 3. Generate embeddings
        chunk_embeddings = self._generate_embeddings_for_chunks(chunks)
        reference_embeddings = self._generate_embeddings_for_references(reference_questions)

        if not any(e is not None for e in chunk_embeddings):
            return {"success": False, "error": "Failed to generate any chunk embeddings", "stage": "embeddings"}
        if not any(e is not None for e in reference_embeddings):
            return {"success": False, "error": "Failed to generate any reference embeddings", "stage": "embeddings"}

        # 4. Process all questions
        qa_mapping = self._process_all_questions(
            reference_questions,
            chunk_embeddings,
            reference_embeddings,
            chunks,
            vlm_page_lookup=vlm_page_lookup,
            spatial_segments=spatial_segments,
        )

        successful = sum(
            1 for qa in qa_mapping
            if qa.get("student_answer")
            and not qa["student_answer"].startswith(
                ("NO_", "EMPTY_", "EXTRACTION_", "PROCESSING_", "PARSING_", "GENERATION_")
            )
        )

        # ── Save QA mapping to DB ──
        from tools.api_tools import save_qa_mapping_to_db
        save_result = save_qa_mapping_to_db(
            sid, question_paper_uuid, subid, roll_no,
            qa_mapping, successful,
        )
        logger.info(f"QA mapping DB save: {save_result}")

        return {
            "success": True,
            "qa_mapping": qa_mapping,
            "total_questions": len(qa_mapping),
            "successful_extractions": successful,
        }

    # ------------------------------------------------------------------
    # Embedding generation
    # ------------------------------------------------------------------

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Generate an OpenAI embedding for text."""
        clean = text.strip()
        if not clean:
            return None
        if len(clean) > 8000:
            clean = clean[:8000]

        try:
            response = self.embedding_client.embeddings.create(input=clean, model=self.embedding_model)
            return [float(x) for x in response.data[0].embedding]
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return None

    def _generate_embeddings_for_chunks(self, chunks: List[Dict]) -> List[Optional[List[float]]]:
        """Generate embeddings for all chunks."""
        embeddings = []
        for i, chunk in enumerate(chunks):
            text = chunk.get("chunk_text", "").strip()
            if text:
                emb = self._get_embedding(text)
                embeddings.append(emb)
                if emb:
                    logger.debug(f"Embedded chunk {i}")
                else:
                    logger.warning(f"Failed to embed chunk {i}")
            else:
                embeddings.append(None)
        logger.info(f"Generated {sum(1 for e in embeddings if e)} / {len(embeddings)} chunk embeddings")
        return embeddings

    def _generate_embeddings_for_references(self, references: List[Dict]) -> List[Optional[List[float]]]:
        """Generate embeddings for reference questions (question text only)."""
        embeddings = []
        for i, ref in enumerate(references):
            text = ref.get("question", "").strip()
            if text:
                emb = self._get_embedding(text)
                embeddings.append(emb)
            else:
                embeddings.append(None)
        logger.info(f"Generated {sum(1 for e in embeddings if e)} / {len(embeddings)} reference embeddings")
        return embeddings

    # ------------------------------------------------------------------
    # Cosine similarity + chunk matching
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        a_np, b_np = np.array(a), np.array(b)
        norm_a, norm_b = np.linalg.norm(a_np), np.linalg.norm(b_np)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a_np, b_np) / (norm_a * norm_b))

    def _find_best_chunks(
        self,
        ref_embedding: List[float],
        chunk_embeddings: List[Optional[List[float]]],
        chunks: List[Dict],
    ) -> List[tuple]:
        """Find top-k chunks most similar to a reference question."""
        sims = []
        for j, c_emb in enumerate(chunk_embeddings):
            if c_emb is not None:
                score = self._cosine_similarity(ref_embedding, c_emb)
                sims.append((j, score))

        sims.sort(key=lambda x: x[1], reverse=True)
        top = sims[: self.top_k]
        top.sort(key=lambda x: x[0])  # Restore original order
        return top

    # ------------------------------------------------------------------
    # VLM context builder (same logic as restructure_service)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_vlm_context(source_pages: List[int], vlm_page_lookup: Dict) -> str:
        """Build VLM context string for given source pages (0-indexed)."""
        if not vlm_page_lookup or not source_pages:
            return ""

        parts = []
        for page_num in sorted(vlm_page_lookup.keys()):
            page_data = vlm_page_lookup.get(page_num)
            if not page_data:
                continue

            page_parts = [f"--- Page {page_data['vlm_page_number']} ---"]
            if page_data.get("page_header"):
                page_parts.append(f"Header: {page_data['page_header']}")
            if page_data.get("section"):
                page_parts.append(f"Section: {page_data['section']}")

            for q in page_data.get("questions", []):
                q_num = q.get("question_number", "unknown")
                answer_text = q.get("answer_text", "")
                if answer_text:
                    page_parts.append(f"[HANDWRITTEN TEXT for Q{q_num}]: {answer_text}")

                question_text = q.get("question_text", "")
                if question_text:
                    page_parts.append(f"[QUESTION TEXT Q{q_num}]: {question_text}")

                equations = q.get("equations", [])
                if equations:
                    page_parts.append(f"[EQUATIONS Q{q_num}]: {'; '.join(str(e) for e in equations)}")

                if q.get("has_diagram", False):
                    desc = q.get("diagram_description", "")
                    if desc:
                        page_parts.append(f"[DIAGRAM Q{q_num}]: {desc}")

                table_data = q.get("table_data")
                if table_data and isinstance(table_data, dict):
                    table_str = f"Description: {table_data.get('description', '')}"
                    headers = table_data.get("headers", [])
                    rows = table_data.get("rows", [])
                    if headers:
                        table_str += f", Headers: {headers}"
                    if rows:
                        table_str += f", Rows: {rows[:5]}"
                    page_parts.append(f"[TABLE Q{q_num}]: {table_str}")

                notes = q.get("additional_notes", "")
                if notes:
                    page_parts.append(f"[NOTES Q{q_num}]: {notes}")

            if len(page_parts) > 1:
                parts.append("\n".join(page_parts))

        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # LLM extraction per question
    # ------------------------------------------------------------------

    def _generate_qa_mapping(
        self,
        question: str,
        reference_answer: str,
        student_chunks_text: str,
        question_number: Any = None,
        vlm_context: str = "",
        search_hints: str = "",
        question_type: str = "",
        spatial_text: str = "",
    ) -> Dict[str, str]:
        """Generate QA mapping using GPT — extract the student answer."""
        cleaned_chunks = " ".join(student_chunks_text.split())

        vlm_section = ""
        if vlm_context:
            vlm_section = f"""

Visual Content from the same pages (detected by Vision Model):
{vlm_context}

IMPORTANT: The visual content above includes diagrams, equations, handwritten text,
and tables detected on the same pages as the student text. Use this to get a COMPLETE
picture of the student's answer — the OCR text may miss diagrams, equations, or
handwritten parts that the vision model captured."""

        # Build question type context section
        type_section = ""
        if search_hints or question_type:
            type_section = f"""

QUESTION TYPE ANALYSIS:
Type: {question_type or 'unknown'}
Search Guidance: {search_hints}

IMPORTANT: Use the search guidance above to find the RIGHT kind of answer.
For example, if this is an MCQ, the student may have written just a single letter like 'A' or '(b)'.
If this is a calculation, look for step-by-step working with numbers and equations.
Do NOT dismiss a valid short answer just because it seems too brief."""

        # Build spatial context section (from bounding box analysis)
        spatial_section = ""
        if spatial_text:
            spatial_section = f"""

SPATIAL CONTEXT (from bounding box analysis — HIGHEST PRIORITY):
The following text was spatially identified as belonging to Question {question_number}
based on its position on the page (between the question number label and the next question):

\"\"\"{spatial_text}\"\"\"

IMPORTANT: This spatially-segmented text is the MOST RELIABLE source for this question's
answer because it was identified by physical position on the page. PRIORITIZE this text
over the general OCR chunks below when they conflict."""

        prompt = f"""You are extracting a student's answer from their handwritten answer sheet.

PRIORITY ORDER for finding the answer:
1. SPATIAL CONTEXT (HIGHEST) — text physically located near question {question_number} on the page
2. READING ORDER — follow the sequential text flow on the page; answers appear AFTER their question number
3. QUESTION NUMBERS — use numbers like "{question_number})", "Q{question_number}", "{question_number}." as anchors to locate where the answer starts and ends

{spatial_section}

Question {question_number}: "{question}"

Reference Answer (context only): "{reference_answer}"
{type_section}

Student Text (OCR — in reading order):
"{cleaned_chunks}"
{vlm_section}

EXTRACTION RULES:
- The answer for question {question_number} starts RIGHT AFTER the question number label "{question_number}" in the text
- The answer ENDS when you see the NEXT question number (e.g., "{int(question_number) + 1 if str(question_number).isdigit() else '?'}") or end of text
- ACCEPT answers of ANY length — even a single word like "Mollusca" or a single letter like "A"
- For MCQs: look for a circled/written letter (a/b/c/d) or short option text near the question number
- Do NOT skip short answers — they are often the correct extraction
- Preserve the student's exact text — no corrections, no paraphrasing
- Include diagram descriptions from visual content if relevant
- If you genuinely cannot find ANY text near question {question_number}, return "NO_ANSWER_FOUND"

Output (JSON ONLY, no markdown, no explanation):
{{
    "question": "the exact question text",
    "reference_answer": "the reference answer",
    "student_answer": "the extracted answer — even if just one word"
}}"""

        try:
            # Use direct OpenAI API call instead of Strands agent loop
            # to avoid MaxTokensReachedException from agent loop overhead.
            # This is a simple one-shot prompt → JSON extraction with no tools.
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a precise assistant that extracts student answers "
                        "using both OCR text and visual content. Combine all sources "
                        "for a complete answer. Always return valid JSON only — no markdown fences, no explanation."
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            response = self.embedding_client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=self.max_tokens,
                temperature=0,
            )
            answer_text = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason

            # If truncated or empty, retry with a shorter prompt
            if not answer_text.strip() or finish_reason == "length":
                logger.warning(
                    f"QA response empty or truncated (finish_reason={finish_reason}, "
                    f"len={len(answer_text)}), retrying with shorter prompt..."
                )
                short_prompt = (
                    f'Extract the student answer for: "{question[:200]}"\n'
                    f'From this text:\n"{cleaned_chunks[:3000]}"\n'
                    f'{spatial_section[:1000] if spatial_section else ""}\n'
                    f'Return JSON only: {{"question":"...","reference_answer":"...","student_answer":"..."}}'
                )
                response = self.embedding_client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "Extract student answers. Return valid JSON only."},
                        {"role": "user", "content": short_prompt},
                    ],
                    max_completion_tokens=self.max_tokens,
                )
                answer_text = response.choices[0].message.content or ""

            # Remove markdown fences
            answer_text = answer_text.strip()
            if answer_text.startswith("```json"):
                answer_text = "\n".join(answer_text.split("\n")[1:-1])
            elif answer_text.startswith("```"):
                answer_text = "\n".join(answer_text.split("\n")[1:-1])
            answer_text = answer_text.strip()

            if not answer_text:
                logger.warning(f"Empty response for question: {question[:50]}...")
                return {
                    "question": question,
                    "reference_answer": reference_answer,
                    "student_answer": "GENERATION_ERROR",
                    **({"question_number": question_number} if question_number else {}),
                }

            qa_pair = json.loads(answer_text)

            if not all(k in qa_pair for k in ("question", "reference_answer", "student_answer")):
                qa_pair = {
                    "question": question,
                    "reference_answer": reference_answer,
                    "student_answer": "INVALID_RESPONSE_STRUCTURE",
                }

            if question_number is not None:
                qa_pair["question_number"] = question_number

            return qa_pair

        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error for question: {question[:50]}... Error: {e}")
            result = {"question": question, "reference_answer": reference_answer, "student_answer": "PARSING_ERROR"}
            if question_number is not None:
                result["question_number"] = question_number
            return result

        except Exception as e:
            logger.error(f"Error generating QA mapping: {e}")
            result = {"question": question, "reference_answer": reference_answer, "student_answer": "GENERATION_ERROR"}
            if question_number is not None:
                result["question_number"] = question_number
            return result

    # ------------------------------------------------------------------
    # Spatial question segmentation (bounding box analysis)
    # ------------------------------------------------------------------

    # Regex for question number labels at the start of a line
    _Q_NUM_PATTERN = re.compile(
        r'^\s*'
        r'(?:'
        r'(?:Q|Ques(?:tion)?|Ans(?:wer)?|Sol(?:ution)?)[.:\s]*'
        r')?'
        r'(\d{1,3})'
        r'[.):\s]',
        re.IGNORECASE,
    )

    def _build_spatial_question_segments(
        self, ocr_pages: List[Dict]
    ) -> Optional[Dict[int, Dict]]:
        """
        Use bounding box Y-coordinates to segment OCR text by question number.

        Scans each page for lines that match question number patterns
        (e.g. "1.", "Q2:", "Answer 3") and uses the vertical position to
        assign all subsequent text to that question until the next label.

        Returns:
            Dict mapping question_number (int) -> {
                "text": str,         # student text for this question
                "pages": [int],      # page numbers
                "y_start": float,    # start Y on first page
                "y_end": float,      # end Y on last page
                "confidence": float, # avg OCR confidence
            }
            Or None if no question labels were detected.
        """
        if not ocr_pages:
            return None

        # Collect all labelled positions across pages
        # Each entry: (page_number, y_position, question_number, line_index)
        labels = []
        all_page_lines = {}  # page_number -> list of lines

        for page in ocr_pages:
            page_num = page.get("page_number", 0)
            lines = page.get("lines", [])
            all_page_lines[page_num] = lines

            for line_idx, line in enumerate(lines):
                text = line.get("text", "").strip()
                bbox = line.get("boundingBox", [])

                if not text or len(bbox) < 4:
                    continue

                match = self._Q_NUM_PATTERN.match(text)
                if match:
                    q_num = int(match.group(1))
                    y_pos = float(bbox[1])  # y0 = top of bounding box
                    # Heuristic: question labels are usually at the left margin
                    x_pos = float(bbox[0])
                    labels.append({
                        "page": page_num,
                        "line_idx": line_idx,
                        "y_pos": y_pos,
                        "x_pos": x_pos,
                        "q_num": q_num,
                    })

        if not labels:
            return None

        # Sort labels by page then Y position
        labels.sort(key=lambda lbl: (lbl["page"], lbl["y_pos"]))

        # Deduplicate: if same q_num appears multiple times, keep the first
        seen_q_nums = set()
        unique_labels = []
        for lbl in labels:
            if lbl["q_num"] not in seen_q_nums:
                seen_q_nums.add(lbl["q_num"])
                unique_labels.append(lbl)
        labels = unique_labels

        logger.info(
            f"Spatial analysis found {len(labels)} question labels: "
            f"{[lbl['q_num'] for lbl in labels]}"
        )

        # Build segments: for each label, collect text until the next label
        segments = {}
        for i, lbl in enumerate(labels):
            q_num = lbl["q_num"]
            start_page = lbl["page"]
            start_line_idx = lbl["line_idx"]

            # Determine end boundary
            if i + 1 < len(labels):
                end_page = labels[i + 1]["page"]
                end_line_idx = labels[i + 1]["line_idx"]
            else:
                # Last label: goes to end of document
                end_page = max(all_page_lines.keys()) if all_page_lines else start_page
                end_line_idx = len(all_page_lines.get(end_page, [])) + 1

            # Collect text lines for this segment
            text_parts = []
            segment_pages = []
            confidences = []
            y_start = lbl["y_pos"]
            y_end = y_start

            for page_num in sorted(all_page_lines.keys()):
                if page_num < start_page or page_num > end_page:
                    continue

                lines = all_page_lines[page_num]
                page_added = False

                for line_idx, line in enumerate(lines):
                    # Determine if this line is within our segment
                    if page_num == start_page and line_idx < start_line_idx:
                        continue
                    if page_num == end_page and line_idx >= end_line_idx:
                        break

                    text = line.get("text", "").strip()
                    if text:
                        text_parts.append(text)
                        conf = line.get("confidence")
                        if conf is not None:
                            confidences.append(conf)
                        bbox = line.get("boundingBox", [])
                        if len(bbox) >= 4:
                            y_end = max(y_end, float(bbox[3]))  # y1 = bottom
                        if not page_added:
                            segment_pages.append(page_num)
                            page_added = True

            if text_parts:
                segments[q_num] = {
                    "text": "\n".join(text_parts),
                    "pages": segment_pages,
                    "y_start": y_start,
                    "y_end": y_end,
                    "confidence": (
                        sum(confidences) / len(confidences) if confidences else 0.0
                    ),
                }

        return segments if segments else None

    # ------------------------------------------------------------------
    # Spatial + Chunk text fusion
    # ------------------------------------------------------------------

    def _merge_spatial_and_chunks(
        self,
        spatial_text: str,
        spatial_pages: List[int],
        top_chunks: List[tuple],
        chunks: List[Dict],
    ) -> str:
        """
        Merge spatial segment text (from bounding box analysis) with
        embedding-matched chunk text to produce a single, comprehensive
        student text for the LLM.

        Strategy:
          1. Start with spatial text as the base (highest positional confidence)
          2. Collect chunk text ONLY from pages NOT already covered by
             the spatial segment (to avoid duplication)
          3. For chunks from the SAME pages as the spatial segment,
             only include sentences that are genuinely new (not already
             present in the spatial text)
          4. Concatenate: spatial text + supplementary chunk text

        Returns:
            Fused student text string.
        """
        if not spatial_text and not top_chunks:
            return ""

        # If only one source is available, return it directly
        if not spatial_text:
            parts = []
            for idx, _ in (top_chunks or []):
                if 0 <= idx < len(chunks):
                    ct = chunks[idx].get("chunk_text", "").strip()
                    if ct:
                        parts.append(ct)
            return " ".join(parts)

        if not top_chunks:
            return spatial_text

        # ── Both sources available — fuse them ──
        spatial_pages_set = set(spatial_pages)

        # Normalize spatial text for overlap detection
        spatial_words = set(spatial_text.lower().split())

        supplementary_parts = []
        same_page_extras = []

        for idx, sim_score in top_chunks:
            if not (0 <= idx < len(chunks)):
                continue
            ct = chunks[idx].get("chunk_text", "").strip()
            if not ct:
                continue

            chunk_page = chunks[idx].get("page_number")

            if chunk_page is not None and chunk_page not in spatial_pages_set:
                # Chunk is from a DIFFERENT page → likely a continuation
                # or related content the spatial segment missed
                supplementary_parts.append(ct)
                logger.debug(
                    f"Fusion: adding chunk from page {chunk_page} "
                    f"(not in spatial pages {spatial_pages})"
                )
            else:
                # Chunk is from the SAME page as the spatial segment
                # Only include if it contains significantly new content
                chunk_words = set(ct.lower().split())
                overlap = len(chunk_words & spatial_words)
                total = len(chunk_words)
                overlap_ratio = overlap / total if total > 0 else 1.0

                if overlap_ratio < 0.5:
                    # Less than 50% word overlap → likely new content
                    same_page_extras.append(ct)
                    logger.debug(
                        f"Fusion: adding same-page chunk (overlap={overlap_ratio:.0%}, "
                        f"page={chunk_page})"
                    )
                else:
                    logger.debug(
                        f"Fusion: skipping same-page chunk (overlap={overlap_ratio:.0%}, "
                        f"page={chunk_page}) — already in spatial text"
                    )

        # Assemble fused text
        fused_parts = [spatial_text]

        if same_page_extras:
            fused_parts.append(
                "\n[ADDITIONAL CONTENT FROM SAME PAGE]:\n" +
                " ".join(same_page_extras)
            )

        if supplementary_parts:
            fused_parts.append(
                "\n[CONTINUATION FROM OTHER PAGES]:\n" +
                " ".join(supplementary_parts)
            )

        fused = "\n".join(fused_parts)

        logger.info(
            f"Fusion result: spatial={len(spatial_text)} chars, "
            f"same-page extras={len(same_page_extras)}, "
            f"other-page supplements={len(supplementary_parts)}, "
            f"total fused={len(fused)} chars"
        )

        return fused

    # ------------------------------------------------------------------
    # Single-question processor (used by thread pool)
    # ------------------------------------------------------------------

    def _process_single_question(
        self,
        q_idx: int,
        ref: Dict,
        chunk_embeddings: List[Optional[List[float]]],
        reference_embeddings: List[Optional[List[float]]],
        chunks: List[Dict],
        total: int,
        vlm_page_lookup: Optional[Dict] = None,
        spatial_segments: Optional[Dict[int, Dict]] = None,
    ) -> Dict:
        """Process a single question — thread-safe, no shared mutable state."""
        logger.info(f"Processing question {q_idx + 1}/{total}")

        question_number = ref.get("question_number", q_idx + 1)
        ref_emb = reference_embeddings[q_idx]
        if ref_emb is None:
            return {
                "question": ref["question"],
                "reference_answer": ref["reference_answer"],
                "student_answer": "NO_EMBEDDING",
                "source_pages": [],
            }

        try:
            # ── Spatial segment (bounding box) for this question ──
            spatial_text = ""
            spatial_pages = []
            if spatial_segments and isinstance(question_number, int):
                seg = spatial_segments.get(question_number)
                if seg:
                    spatial_text = seg["text"]
                    spatial_pages = seg.get("pages", [])
                    logger.info(
                        f"Q{question_number}: Spatial segment found "
                        f"({len(spatial_text)} chars, pages {spatial_pages}, "
                        f"conf={seg['confidence']:.2f})"
                    )

            # Find best matching chunks (embedding similarity)
            top_chunks = self._find_best_chunks(ref_emb, chunk_embeddings, chunks)

            # ── No-answer detection (question-type-aware) ──
            SHORT_ANSWER_TYPES = {"mcq", "true_false", "fill_blank", "one_word"}
            q_type = ref.get("question_type", "")
            is_short_type = q_type in SHORT_ANSWER_TYPES

            spatial_min_len = 1 if is_short_type else 15
            has_spatial = bool(
                spatial_text and len(spatial_text.strip()) > spatial_min_len
            )
            spatial_exists_for_others = bool(
                spatial_segments and len(spatial_segments) > 0
            )

            if not has_spatial and spatial_exists_for_others and top_chunks:
                best_sim = max(score for _, score in top_chunks)
                threshold = (
                    Config.QA_SIMILARITY_THRESHOLD * 0.7
                    if is_short_type
                    else Config.QA_SIMILARITY_THRESHOLD
                )
                if best_sim < threshold:
                    logger.info(
                        f"Q{question_number}: NO spatial segment + best chunk "
                        f"similarity {best_sim:.3f} < threshold {threshold} "
                        f"(type={q_type}) "
                        f"→ marking NO_ANSWER_FOUND (student likely skipped)"
                    )
                    return {
                        "question": ref["question"],
                        "reference_answer": ref["reference_answer"],
                        "student_answer": "NO_ANSWER_FOUND",
                        "source_pages": [],
                        "question_type": q_type,
                        "no_answer_reason": (
                            f"No spatial segment found and best chunk similarity "
                            f"({best_sim:.3f}) below threshold ({threshold})"
                        ),
                    }

            if not top_chunks and not spatial_text:
                return {
                    "question": ref["question"],
                    "reference_answer": ref["reference_answer"],
                    "student_answer": "NO_CHUNKS_FOUND",
                    "source_pages": [],
                }

            # Collect source pages
            source_pages = list(spatial_pages)
            for idx, _ in (top_chunks or []):
                if 0 <= idx < len(chunks):
                    pn = chunks[idx].get("page_number")
                    if pn is not None and pn not in source_pages:
                        source_pages.append(pn)
            source_pages.sort()

            # ── Fuse spatial segment + embedding chunks ──
            student_text = self._merge_spatial_and_chunks(
                spatial_text, spatial_pages, top_chunks, chunks,
            )

            if not student_text.strip():
                return {
                    "question": ref["question"],
                    "reference_answer": ref["reference_answer"],
                    "student_answer": "EMPTY_CHUNKS",
                    "source_pages": source_pages,
                }

            # Build VLM context from ALL pages (not just source)
            vlm_context = ""
            if vlm_page_lookup:
                all_pages = sorted(vlm_page_lookup.keys())
                vlm_context = self._build_vlm_context(all_pages, vlm_page_lookup)

            # Generate QA pair via LLM
            qa_pair = self._generate_qa_mapping(
                ref["question"],
                ref["reference_answer"],
                student_text,
                question_number=question_number,
                vlm_context=vlm_context,
                search_hints=ref.get("search_hints", ""),
                question_type=ref.get("question_type_label", ""),
                spatial_text="",
            )
            qa_pair["source_pages"] = source_pages
            qa_pair["spatial_pages"] = spatial_pages
            return qa_pair

        except Exception as e:
            logger.error(f"Error processing question {q_idx + 1}: {e}")
            return {
                "question": ref["question"],
                "reference_answer": ref.get("reference_answer", ""),
                "student_answer": "GENERATION_ERROR",
                "source_pages": [],
            }

    # ------------------------------------------------------------------
    # Parallel orchestrator
    # ------------------------------------------------------------------

    def _process_all_questions(
        self,
        reference_questions: List[Dict],
        chunk_embeddings: List[Optional[List[float]]],
        reference_embeddings: List[Optional[List[float]]],
        chunks: List[Dict],
        vlm_page_lookup: Optional[Dict] = None,
        spatial_segments: Optional[Dict[int, Dict]] = None,
    ) -> List[Dict]:
        """Process all questions in parallel using ThreadPoolExecutor."""
        total = len(reference_questions)
        workers = min(Config.PARALLEL_WORKERS, total)
        logger.info(f"Processing {total} questions with {workers} parallel workers")

        # Pre-allocate results list to maintain order
        results: List[Optional[Dict]] = [None] * total

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for q_idx, ref in enumerate(reference_questions):
                future = executor.submit(
                    self._process_single_question,
                    q_idx, ref,
                    chunk_embeddings, reference_embeddings,
                    chunks, total,
                    vlm_page_lookup, spatial_segments,
                )
                futures[future] = q_idx

            for future in as_completed(futures):
                q_idx = futures[future]
                try:
                    results[q_idx] = future.result()
                except Exception as e:
                    logger.error(f"Thread error for question {q_idx + 1}: {e}")
                    ref = reference_questions[q_idx]
                    results[q_idx] = {
                        "question": ref["question"],
                        "reference_answer": ref.get("reference_answer", ""),
                        "student_answer": "GENERATION_ERROR",
                        "source_pages": [],
                    }

        # Filter out any None entries (shouldn't happen, but safety)
        return [r for r in results if r is not None]
