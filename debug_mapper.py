"""
Debug Mapper — Diagnostic Tool for QA Mapping Failures
========================================================
Replays the QA mapping pipeline step-by-step, logging detailed intermediate
data at each stage to diagnose why specific questions fail to map.

Usage:
    python debug_mapper.py --sid <SID> --uuid <UUID> --subid <SUBID> --roll <ROLL>
    python debug_mapper.py --sid <SID> --uuid <UUID> --subid <SUBID> --roll <ROLL> --questions 3,7
    python debug_mapper.py --sid <SID> --uuid <UUID> --subid <SUBID> --roll <ROLL> --dry-run
    python debug_mapper.py --sid <SID> --uuid <UUID> --subid <SUBID> --roll <ROLL> --save-report
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from tools.api_tools import (
    fetch_reference_questions,
    fetch_chunk_data,
    fetch_ocr_data,
    fetch_vlm_json,
)
from agents.question_analyzer_agent import QuestionAnalyzerAgent

# ---------------------------------------------------------------------------
# ANSI colour helpers
# ---------------------------------------------------------------------------
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

FAILURE_MARKERS = {
    "NO_ANSWER_FOUND", "NO_CHUNKS_FOUND", "EMPTY_CHUNKS",
    "NO_EMBEDDING", "GENERATION_ERROR", "PARSING_ERROR",
    "INVALID_RESPONSE_STRUCTURE",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("debug_mapper")


# =====================================================================
# Core Debugger Class
# =====================================================================

class MapperDebugger:
    """
    Replays the QA mapping pipeline and captures diagnostic data
    at every stage for each question.
    """

    def __init__(self, verbose: bool = False):
        Config.validate()
        import openai
        self.embedding_client = openai.OpenAI(api_key=Config.OPENAI_API_KEY)
        self.embedding_model = Config.EMBEDDING_MODEL
        self.qa_model = Config.QA_MODEL
        self.top_k = Config.QA_TOP_K
        self.similarity_threshold = Config.QA_SIMILARITY_THRESHOLD
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Embedding helpers (mirrors QAMappingAgent)
    # ------------------------------------------------------------------

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        clean = text.strip()
        if not clean:
            return None
        if len(clean) > 8000:
            clean = clean[:8000]
        try:
            resp = self.embedding_client.embeddings.create(
                input=clean, model=self.embedding_model
            )
            return [float(x) for x in resp.data[0].embedding]
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return None

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        a_np, b_np = np.array(a), np.array(b)
        norm_a, norm_b = np.linalg.norm(a_np), np.linalg.norm(b_np)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a_np, b_np) / (norm_a * norm_b))

    # ------------------------------------------------------------------
    # Spatial segmentation (mirrors QAMappingAgent)
    # ------------------------------------------------------------------

    import re
    _Q_NUM_PATTERN = re.compile(
        r'^\s*'
        r'(?:'
        r'(?:Q|Ques(?:tion)?|Ans(?:wer)?|Sol(?:ution)?)[.:\s]*'
        r')?'
        r'(\d{1,3})'
        r'[.):\s]',
        re.IGNORECASE,
    )

    def _build_spatial_segments(self, ocr_pages: List[Dict]) -> Optional[Dict[int, Dict]]:
        """Build spatial segments from OCR bounding-box data."""
        if not ocr_pages:
            return None

        labels = []
        all_page_lines: Dict[int, list] = {}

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
                    labels.append({
                        "page": page_num,
                        "line_idx": line_idx,
                        "y_pos": float(bbox[1]),
                        "x_pos": float(bbox[0]),
                        "q_num": int(match.group(1)),
                    })

        if not labels:
            return None

        labels.sort(key=lambda lbl: (lbl["page"], lbl["y_pos"]))

        seen = set()
        unique = []
        for lbl in labels:
            if lbl["q_num"] not in seen:
                seen.add(lbl["q_num"])
                unique.append(lbl)
        labels = unique

        segments: Dict[int, Dict] = {}
        for i, lbl in enumerate(labels):
            q_num = lbl["q_num"]
            start_page = lbl["page"]
            start_line_idx = lbl["line_idx"]

            if i + 1 < len(labels):
                end_page = labels[i + 1]["page"]
                end_line_idx = labels[i + 1]["line_idx"]
            else:
                end_page = max(all_page_lines.keys()) if all_page_lines else start_page
                end_line_idx = len(all_page_lines.get(end_page, [])) + 1

            text_parts = []
            segment_pages = []
            for pn in sorted(all_page_lines.keys()):
                if pn < start_page or pn > end_page:
                    continue
                lines = all_page_lines[pn]
                page_added = False
                for li, line in enumerate(lines):
                    if pn == start_page and li < start_line_idx:
                        continue
                    if pn == end_page and li >= end_line_idx:
                        break
                    t = line.get("text", "").strip()
                    if t:
                        text_parts.append(t)
                        if not page_added:
                            segment_pages.append(pn)
                            page_added = True

            if text_parts:
                segments[q_num] = {
                    "text": "\n".join(text_parts),
                    "pages": segment_pages,
                }

        return segments if segments else None

    # ------------------------------------------------------------------
    # LLM extraction (single question, diagnostic mode)
    # ------------------------------------------------------------------

    def _llm_extract(
        self,
        question: str,
        reference_answer: str,
        student_text: str,
        question_number: Any,
    ) -> Dict[str, Any]:
        """Run LLM extraction and capture the raw response for debugging."""
        import openai as _openai

        prompt = (
            f'Extract the student answer for Question {question_number}.\n'
            f'Question: "{question[:300]}"\n'
            f'Reference Answer (context only): "{reference_answer[:200]}"\n\n'
            f'Student Text (OCR):\n"{student_text[:6000]}"\n\n'
            f'Return JSON only: {{"question":"...","reference_answer":"...","student_answer":"..."}}'
        )

        try:
            response = self.embedding_client.chat.completions.create(
                model=self.qa_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract student answers from OCR text. "
                            "Return valid JSON only — no markdown, no explanation."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_completion_tokens=Config.QA_MAX_TOKENS,
                temperature=0,
            )
            raw_text = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason
            usage = {
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            }

            # Clean markdown fences
            clean = raw_text.strip()
            if clean.startswith("```json"):
                clean = "\n".join(clean.split("\n")[1:-1])
            elif clean.startswith("```"):
                clean = "\n".join(clean.split("\n")[1:-1])
            clean = clean.strip()

            parsed = None
            parse_error = None
            try:
                parsed = json.loads(clean)
            except json.JSONDecodeError as e:
                parse_error = str(e)

            return {
                "raw_response": raw_text[:2000],
                "finish_reason": finish_reason,
                "usage": usage,
                "parsed": parsed,
                "parse_error": parse_error,
                "student_answer": (
                    parsed.get("student_answer", "PARSING_ERROR")
                    if parsed
                    else "PARSING_ERROR"
                ),
            }
        except Exception as e:
            return {
                "raw_response": "",
                "finish_reason": "error",
                "usage": {},
                "parsed": None,
                "parse_error": str(e),
                "student_answer": "GENERATION_ERROR",
            }

    # ------------------------------------------------------------------
    # Main diagnostic run
    # ------------------------------------------------------------------

    def run(
        self,
        sid: str,
        question_paper_uuid: str,
        subid: str,
        roll_no: str,
        question_numbers: Optional[List[int]] = None,
        dry_run: bool = False,
        diagram_detection_json: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Run the full diagnostic pipeline and return a structured report.

        Args:
            question_numbers: If set, debug only these question numbers.
            dry_run: If True, skip LLM calls (embedding + spatial analysis only).
            diagram_detection_json: If provided, matched diagram URLs are
                attached to each question at the end.
        """
        report: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "params": {
                "sid": sid,
                "question_paper_uuid": question_paper_uuid,
                "subid": subid,
                "roll_no": roll_no,
                "question_filter": question_numbers,
                "dry_run": dry_run,
            },
            "config": {
                "qa_model": self.qa_model,
                "embedding_model": self.embedding_model,
                "top_k": self.top_k,
                "similarity_threshold": self.similarity_threshold,
            },
            "stages": {},
            "questions": [],
            "summary": {},
        }

        # ==============================================================
        # Stage 1: Fetch Reference Questions
        # ==============================================================
        self._print_header("Stage 1: Fetching Reference Questions")
        ref_result = fetch_reference_questions(question_paper_uuid)
        if not ref_result["success"]:
            report["stages"]["reference_fetch"] = {
                "success": False, "error": ref_result["error"]
            }
            self._print_error(f"FAILED: {ref_result['error']}")
            return report

        all_refs = ref_result["data"]
        report["stages"]["reference_fetch"] = {
            "success": True, "total_questions": len(all_refs),
        }
        self._print_ok(f"Loaded {len(all_refs)} reference questions")

        # ==============================================================
        # Stage 2: Question Analysis
        # ==============================================================
        self._print_header("Stage 2: Analyzing Question Types")
        try:
            analyzer = QuestionAnalyzerAgent()
            analyzed_refs = analyzer.analyze_questions(all_refs, use_llm_fallback=False)
        except Exception as e:
            analyzed_refs = all_refs
            logger.warning(f"Question analysis failed: {e}")

        type_summary = {}
        for ref in analyzed_refs:
            qt = ref.get("question_type", "unknown")
            type_summary[qt] = type_summary.get(qt, 0) + 1
        report["stages"]["question_analysis"] = {"type_distribution": type_summary}
        self._print_ok(f"Types: {type_summary}")

        # Filter if needed
        if question_numbers:
            filtered_refs = [
                r for r in analyzed_refs
                if r.get("question_number") in question_numbers
            ]
            if not filtered_refs:
                self._print_warn(
                    f"No matching questions for filter {question_numbers}. "
                    f"Available: {[r.get('question_number') for r in analyzed_refs]}"
                )
                return report
            self._print_ok(
                f"Filtering to {len(filtered_refs)} question(s): {question_numbers}"
            )
        else:
            filtered_refs = analyzed_refs

        # ==============================================================
        # Stage 3: Fetch Chunk Data
        # ==============================================================
        self._print_header("Stage 3: Fetching Chunk Data")
        chunk_result = fetch_chunk_data(sid, question_paper_uuid, subid, roll_no)
        if not chunk_result["success"]:
            report["stages"]["chunk_fetch"] = {
                "success": False, "error": chunk_result["error"]
            }
            self._print_error(f"FAILED: {chunk_result['error']}")
            return report

        chunks = chunk_result["data"]["chunks"]
        report["stages"]["chunk_fetch"] = {
            "success": True,
            "total_chunks": len(chunks),
            "chunks_preview": [
                {
                    "index": i,
                    "page": c.get("page_number"),
                    "text_preview": c.get("chunk_text", "")[:100],
                    "text_length": len(c.get("chunk_text", "")),
                }
                for i, c in enumerate(chunks)
            ],
        }
        self._print_ok(f"Loaded {len(chunks)} chunks")
        for i, c in enumerate(chunks):
            ct = c.get("chunk_text", "")
            pn = c.get("page_number", "?")
            print(f"  {DIM}Chunk {i} (page {pn}, {len(ct)} chars): "
                  f"{ct[:80].replace(chr(10), ' ')}...{RESET}")

        # ==============================================================
        # Stage 4: Fetch OCR Data + Build Spatial Segments
        # ==============================================================
        self._print_header("Stage 4: Building Spatial Segments (OCR Bounding Boxes)")
        spatial_segments = None
        ocr_result = fetch_ocr_data(sid, question_paper_uuid, subid, roll_no)
        if ocr_result["success"]:
            spatial_segments = self._build_spatial_segments(ocr_result["data"])
            if spatial_segments:
                self._print_ok(
                    f"Built {len(spatial_segments)} spatial segments: "
                    f"Q{list(spatial_segments.keys())}"
                )
                for qn, seg in spatial_segments.items():
                    print(f"  {DIM}Q{qn}: {len(seg['text'])} chars, "
                          f"pages {seg['pages']}{RESET}")
            else:
                self._print_warn("No spatial segments found (no question number "
                                 "labels detected in OCR)")
        else:
            self._print_warn(f"OCR data unavailable: {ocr_result.get('error')}")

        report["stages"]["spatial_analysis"] = {
            "available": spatial_segments is not None,
            "segments": (
                {
                    str(k): {
                        "text_length": len(v["text"]),
                        "pages": v["pages"],
                        "text_preview": v["text"][:150],
                    }
                    for k, v in spatial_segments.items()
                }
                if spatial_segments
                else {}
            ),
        }

        # ==============================================================
        # Stage 5: Generate Embeddings
        # ==============================================================
        self._print_header("Stage 5: Generating Embeddings")

        # Chunk embeddings
        chunk_embeddings = []
        for i, chunk in enumerate(chunks):
            text = chunk.get("chunk_text", "").strip()
            if text:
                emb = self._get_embedding(text)
                chunk_embeddings.append(emb)
            else:
                chunk_embeddings.append(None)

        valid_chunk_embs = sum(1 for e in chunk_embeddings if e is not None)
        self._print_ok(f"Chunk embeddings: {valid_chunk_embs}/{len(chunks)} succeeded")

        # Reference embeddings (only for filtered questions)
        ref_embeddings = {}
        for ref in filtered_refs:
            qn = ref.get("question_number", "?")
            text = ref.get("question", "").strip()
            if text:
                emb = self._get_embedding(text)
                ref_embeddings[qn] = emb
                status = "OK" if emb else "FAILED"
                level = GREEN if emb else RED
                print(f"  {level}Q{qn} embedding: {status}{RESET}")
            else:
                ref_embeddings[qn] = None
                print(f"  {RED}Q{qn} embedding: FAILED (empty question text){RESET}")

        report["stages"]["embeddings"] = {
            "chunk_embeddings_success": valid_chunk_embs,
            "chunk_embeddings_total": len(chunks),
            "reference_embeddings_success": sum(
                1 for e in ref_embeddings.values() if e is not None
            ),
            "reference_embeddings_total": len(ref_embeddings),
        }

        # ==============================================================
        # Stage 6: Per-Question Diagnostic
        # ==============================================================
        self._print_header("Stage 6: Per-Question Diagnostic Analysis")

        for ref in filtered_refs:
            q_num = ref.get("question_number", "?")
            question_text = ref.get("question", "")
            reference_answer = ref.get("reference_answer", "")
            q_type = ref.get("question_type", "unknown")
            search_hints = ref.get("search_hints", "")

            print(f"\n{'='*70}")
            print(f"{BOLD}{CYAN}  Question {q_num}: {question_text[:80]}...{RESET}")
            print(f"  Type: {q_type}  |  Ref answer: {reference_answer[:60]}...")
            print(f"{'='*70}")

            q_report: Dict[str, Any] = {
                "question_number": q_num,
                "question_text": question_text,
                "question_type": q_type,
                "reference_answer_preview": reference_answer[:200],
                "search_hints": search_hints,
                "stages": {},
                "verdict": "UNKNOWN",
                "root_cause": "",
            }

            # ── 6a. Embedding similarity ──
            ref_emb = ref_embeddings.get(q_num)
            if ref_emb is None:
                q_report["stages"]["embedding"] = {"status": "FAILED_NO_EMBEDDING"}
                q_report["verdict"] = "NO_EMBEDDING"
                q_report["root_cause"] = (
                    "Could not generate an embedding for this question text. "
                    "Check if the question text is empty or the OpenAI API is failing."
                )
                self._print_error(f"Q{q_num}: NO EMBEDDING — cannot proceed")
                report["questions"].append(q_report)
                continue

            similarities = []
            for j, c_emb in enumerate(chunk_embeddings):
                if c_emb is not None:
                    score = self._cosine_similarity(ref_emb, c_emb)
                    similarities.append((j, score))

            similarities.sort(key=lambda x: x[1], reverse=True)
            top_chunks = similarities[:self.top_k]

            # Print similarity table
            print(f"\n  {BOLD}Embedding Similarity (top {self.top_k}):{RESET}")
            print(f"  {'Rank':<6}{'Chunk':<8}{'Page':<7}{'Score':<10}{'Status':<12}{'Preview'}")
            print(f"  {'-'*80}")

            q_report["stages"]["embedding_similarity"] = {
                "top_k_chunks": [],
                "all_similarities": [
                    {"chunk_idx": idx, "score": round(s, 4)}
                    for idx, s in similarities[:10]
                ],
            }

            SHORT_ANSWER_TYPES = {"mcq", "true_false", "fill_blank", "one_word"}
            is_short = q_type in SHORT_ANSWER_TYPES
            threshold = (
                self.similarity_threshold * 0.7
                if is_short
                else self.similarity_threshold
            )

            for rank, (idx, score) in enumerate(top_chunks, 1):
                page = chunks[idx].get("page_number", "?")
                preview = chunks[idx].get("chunk_text", "")[:50].replace("\n", " ")
                if score >= threshold:
                    color = GREEN
                    status = "ABOVE"
                elif score >= threshold * 0.85:
                    color = YELLOW
                    status = "MARGINAL"
                else:
                    color = RED
                    status = "BELOW"
                print(f"  {color}{rank:<6}{idx:<8}{page:<7}{score:<10.4f}"
                      f"{status:<12}{preview}{RESET}")

                q_report["stages"]["embedding_similarity"]["top_k_chunks"].append({
                    "rank": rank,
                    "chunk_idx": idx,
                    "page": page,
                    "score": round(score, 4),
                    "status": status,
                    "text_preview": chunks[idx].get("chunk_text", "")[:150],
                })

            best_sim = top_chunks[0][1] if top_chunks else 0.0
            print(f"\n  Threshold: {threshold:.3f} "
                  f"(base={self.similarity_threshold}, "
                  f"adjusted={'yes' if is_short else 'no'} for {q_type})")
            print(f"  Best similarity: {best_sim:.4f} — "
                  f"{'PASS' if best_sim >= threshold else 'FAIL'}")

            # ── 6b. Spatial segment ──
            spatial_text = ""
            spatial_pages = []
            has_spatial = False
            if spatial_segments and isinstance(q_num, int):
                seg = spatial_segments.get(q_num)
                if seg:
                    spatial_text = seg["text"]
                    spatial_pages = seg.get("pages", [])
                    spatial_min_len = 1 if is_short else 15
                    has_spatial = len(spatial_text.strip()) > spatial_min_len
                    color = GREEN if has_spatial else YELLOW
                    print(f"\n  {color}Spatial segment: "
                          f"{'FOUND' if has_spatial else 'TOO SHORT'} "
                          f"({len(spatial_text)} chars, pages {spatial_pages}){RESET}")
                    if self.verbose:
                        print(f"  {DIM}Spatial text: {spatial_text[:300]}{RESET}")
                else:
                    print(f"\n  {RED}Spatial segment: NOT FOUND for Q{q_num}{RESET}")
            else:
                print(f"\n  {YELLOW}Spatial segments: N/A{RESET}")

            q_report["stages"]["spatial"] = {
                "found": has_spatial,
                "text_length": len(spatial_text),
                "pages": spatial_pages,
                "text_preview": spatial_text[:200] if spatial_text else "",
            }

            # ── 6c. No-answer detection logic ──
            spatial_exists_for_others = bool(
                spatial_segments and len(spatial_segments) > 0
            )

            would_skip = False
            skip_reason = ""
            if not has_spatial and spatial_exists_for_others and top_chunks:
                if best_sim < threshold:
                    would_skip = True
                    skip_reason = (
                        f"No spatial segment + best chunk similarity "
                        f"({best_sim:.3f}) < threshold ({threshold:.3f})"
                    )

            if not top_chunks and not spatial_text:
                would_skip = True
                skip_reason = "No matching chunks and no spatial segment"

            if would_skip:
                print(f"\n  {RED}{BOLD}⚠ WOULD BE SKIPPED: {skip_reason}{RESET}")
                q_report["stages"]["skip_detection"] = {
                    "would_skip": True,
                    "reason": skip_reason,
                }
            else:
                print(f"\n  {GREEN}✓ Would proceed to LLM extraction{RESET}")
                q_report["stages"]["skip_detection"] = {"would_skip": False}

            # ── 6d. Build fused student text ──
            fused_parts = []
            if spatial_text:
                fused_parts.append(spatial_text)
            for idx, _ in top_chunks:
                if 0 <= idx < len(chunks):
                    ct = chunks[idx].get("chunk_text", "").strip()
                    if ct:
                        fused_parts.append(ct)
            student_text = " ".join(fused_parts)

            q_report["stages"]["fused_text"] = {
                "total_length": len(student_text),
                "sources": {
                    "spatial_chars": len(spatial_text),
                    "chunk_chars": len(student_text) - len(spatial_text),
                },
                "preview": student_text[:300],
            }
            print(f"\n  Fused student text: {len(student_text)} chars "
                  f"(spatial={len(spatial_text)}, "
                  f"chunks={len(student_text) - len(spatial_text)})")

            # ── 6e. LLM extraction (unless dry run or would skip) ──
            if dry_run:
                print(f"\n  {YELLOW}[DRY RUN] Skipping LLM extraction{RESET}")
                q_report["stages"]["llm_extraction"] = {"skipped": True, "reason": "dry_run"}
                q_report["verdict"] = "DRY_RUN"
                q_report["root_cause"] = "Dry run — LLM extraction not performed"
            elif would_skip:
                q_report["stages"]["llm_extraction"] = {
                    "skipped": True, "reason": "would_skip"
                }
                q_report["verdict"] = "NO_ANSWER_FOUND"
                q_report["root_cause"] = skip_reason
            elif not student_text.strip():
                q_report["stages"]["llm_extraction"] = {
                    "skipped": True, "reason": "empty_student_text"
                }
                q_report["verdict"] = "EMPTY_CHUNKS"
                q_report["root_cause"] = (
                    "No student text available after fusion — "
                    "all chunks were empty or excluded"
                )
            else:
                print(f"\n  {CYAN}Running LLM extraction...{RESET}")
                llm_result = self._llm_extract(
                    question_text, reference_answer, student_text, q_num
                )

                q_report["stages"]["llm_extraction"] = {
                    "skipped": False,
                    "finish_reason": llm_result["finish_reason"],
                    "usage": llm_result["usage"],
                    "parse_error": llm_result["parse_error"],
                    "raw_response_preview": llm_result["raw_response"][:500],
                    "extracted_answer_preview": (
                        llm_result["student_answer"][:300]
                        if llm_result["student_answer"]
                        else ""
                    ),
                }

                answer = llm_result["student_answer"]
                if answer in FAILURE_MARKERS:
                    color = RED
                    q_report["verdict"] = answer
                    q_report["root_cause"] = self._diagnose_failure(
                        answer, llm_result, best_sim, threshold,
                        has_spatial, student_text
                    )
                else:
                    color = GREEN
                    q_report["verdict"] = "SUCCESS"
                    q_report["root_cause"] = ""

                print(f"  {color}LLM response ({llm_result['finish_reason']}): "
                      f"{answer[:100]}{RESET}")

                if llm_result["parse_error"]:
                    print(f"  {RED}Parse error: {llm_result['parse_error']}{RESET}")

            # ── Print verdict ──
            verdict = q_report["verdict"]
            if verdict == "SUCCESS":
                print(f"\n  {GREEN}{BOLD}✓ VERDICT: SUCCESS{RESET}")
            elif verdict == "DRY_RUN":
                print(f"\n  {YELLOW}{BOLD}⏸ VERDICT: DRY RUN{RESET}")
            else:
                print(f"\n  {RED}{BOLD}✗ VERDICT: {verdict}{RESET}")
                print(f"  {RED}  Root cause: {q_report['root_cause']}{RESET}")

            report["questions"].append(q_report)

        # ==============================================================
        # Summary
        # ==============================================================
        successes = sum(1 for q in report["questions"] if q["verdict"] == "SUCCESS")
        failures = sum(
            1 for q in report["questions"]
            if q["verdict"] in FAILURE_MARKERS
        )
        dry_runs = sum(1 for q in report["questions"] if q["verdict"] == "DRY_RUN")

        report["summary"] = {
            "total_diagnosed": len(report["questions"]),
            "successes": successes,
            "failures": failures,
            "dry_runs": dry_runs,
            "failure_breakdown": {},
        }

        # Failure breakdown
        for q in report["questions"]:
            v = q["verdict"]
            if v in FAILURE_MARKERS:
                report["summary"]["failure_breakdown"][v] = (
                    report["summary"]["failure_breakdown"].get(v, 0) + 1
                )

        # Print summary
        self._print_header("SUMMARY")
        total = len(report["questions"])
        print(f"  Total questions diagnosed: {total}")
        print(f"  {GREEN}Successes: {successes}{RESET}")
        print(f"  {RED}Failures:  {failures}{RESET}")
        if dry_runs:
            print(f"  {YELLOW}Dry runs:  {dry_runs}{RESET}")

        if report["summary"]["failure_breakdown"]:
            print(f"\n  Failure breakdown:")
            for verdict, count in report["summary"]["failure_breakdown"].items():
                print(f"    {RED}• {verdict}: {count}{RESET}")

        # List failing questions with root causes
        failing = [q for q in report["questions"] if q["verdict"] in FAILURE_MARKERS]
        if failing:
            print(f"\n  {BOLD}Failing questions:{RESET}")
            for q in failing:
                print(f"    {RED}Q{q['question_number']}: "
                      f"{q['verdict']} — {q['root_cause'][:100]}{RESET}")

        # ==============================================================
        # Final Step: Attach matched diagrams (if provided)
        # ==============================================================
        if diagram_detection_json and diagram_detection_json.get("diagrams"):
            self._print_header("Diagram Matching (Semantic)")
            diagrams = diagram_detection_json["diagrams"]

            # Generate embeddings for each diagram description
            diag_embeddings = []
            for d in diagrams:
                desc = d.get("description", "").strip()
                if desc:
                    emb = self._get_embedding(desc)
                    diag_embeddings.append(emb)
                else:
                    diag_embeddings.append(None)

            # For each diagram, find best matching question via cosine similarity
            # between diagram description embedding and question text embedding
            question_diagram_map: Dict[Any, List[Dict]] = {}

            for d_idx, d in enumerate(diagrams):
                d_emb = diag_embeddings[d_idx]
                if d_emb is None:
                    print(f"  {YELLOW}Diagram {d_idx+1} ({d.get('page')}): "
                          f"no embedding (empty description){RESET}")
                    continue

                best_q = None
                best_score = -1.0
                scores_table = []

                for q in report["questions"]:
                    q_num = q["question_number"]
                    q_text = q.get("question_text", "").strip()
                    if not q_text:
                        continue
                    q_emb = self._get_embedding(q_text)
                    if q_emb is None:
                        continue
                    score = self._cosine_similarity(d_emb, q_emb)
                    scores_table.append((q_num, score, q_text[:50]))
                    if score > best_score:
                        best_score = score
                        best_q = q_num

                scores_table.sort(key=lambda x: x[1], reverse=True)

                print(f"\n  {BOLD}Diagram {d_idx+1} ({d.get('page')}):{RESET}")
                print(f"  {DIM}Desc: {d.get('description', '')[:100]}{RESET}")
                print(f"  {'Q#':<8}{'Score':<10}{'Question'}")
                print(f"  {'-'*60}")
                for qn, sc, qt in scores_table[:5]:
                    color = GREEN if qn == best_q else DIM
                    marker = " ◀ BEST" if qn == best_q else ""
                    print(f"  {color}Q{qn:<7}{sc:<10.4f}{qt}{marker}{RESET}")

                if best_q is not None:
                    entry = {
                        "url": d.get("url"),
                        "description": d.get("description"),
                        "page": d.get("page"),
                        "confidence": d.get("confidence"),
                        "match_score": round(best_score, 4),
                    }
                    question_diagram_map.setdefault(best_q, []).append(entry)
                    self._print_ok(
                        f"Diagram {d_idx+1} → Q{best_q} "
                        f"(score={best_score:.4f})"
                    )

            # Attach matched diagrams to each question report
            matched_count = 0
            for q in report["questions"]:
                q_num = q["question_number"]
                matched = question_diagram_map.get(q_num, [])
                q["matched_diagrams"] = matched
                if matched:
                    matched_count += 1

            print()
            self._print_ok(
                f"{matched_count}/{len(report['questions'])} questions "
                f"have diagrams attached"
            )

        return report

    # ------------------------------------------------------------------
    # Failure diagnosis
    # ------------------------------------------------------------------

    @staticmethod
    def _diagnose_failure(
        verdict: str,
        llm_result: Dict,
        best_sim: float,
        threshold: float,
        has_spatial: bool,
        student_text: str,
    ) -> str:
        """Generate a human-readable root cause for the failure."""
        causes = []

        if verdict == "NO_EMBEDDING":
            return "Embedding generation failed for this question text."

        if verdict == "NO_CHUNKS_FOUND":
            return "No chunks found with any similarity to this question."

        if verdict == "EMPTY_CHUNKS":
            return "Matched chunks exist but contain no text."

        if best_sim < threshold:
            causes.append(
                f"Low embedding similarity ({best_sim:.3f} vs threshold {threshold:.3f}) — "
                f"the student's OCR text may not semantically match the question"
            )

        if not has_spatial:
            causes.append(
                "No spatial segment — OCR bounding-box analysis didn't find a "
                "question number label for this question on any page"
            )

        if len(student_text.strip()) < 20:
            causes.append(
                f"Very little student text available ({len(student_text.strip())} chars)"
            )

        if verdict == "PARSING_ERROR":
            causes.append(
                f"LLM returned invalid JSON: {llm_result.get('parse_error', 'unknown')}"
            )

        if verdict == "GENERATION_ERROR":
            causes.append(
                f"LLM call failed: {llm_result.get('parse_error', 'unknown error')}"
            )

        if llm_result.get("finish_reason") == "length":
            causes.append("LLM response was truncated (max_tokens reached)")

        if verdict == "NO_ANSWER_FOUND" and not causes:
            causes.append(
                "LLM reviewed the student text but could not find an answer — "
                "the student likely did not attempt this question, or the answer "
                "is in a format the LLM couldn't recognise"
            )

        return "; ".join(causes) if causes else "Unknown failure reason"

    # ------------------------------------------------------------------
    # Printing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _print_header(text: str):
        print(f"\n{BOLD}{CYAN}{'━'*70}")
        print(f"  {text}")
        print(f"{'━'*70}{RESET}")

    @staticmethod
    def _print_ok(text: str):
        print(f"  {GREEN}✓ {text}{RESET}")

    @staticmethod
    def _print_warn(text: str):
        print(f"  {YELLOW}⚠ {text}{RESET}")

    @staticmethod
    def _print_error(text: str):
        print(f"  {RED}✗ {text}{RESET}")


# =====================================================================
# Flask endpoint helper (importable from app.py)
# =====================================================================

def run_debug_diagnostic(
    sid: str,
    question_paper_uuid: str,
    subid: str,
    roll_no: str,
    question_numbers: Optional[List[int]] = None,
    dry_run: bool = False,
    diagram_detection_json: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Run the debug diagnostic (callable from Flask endpoint).
    Returns a JSON-serialisable report dict.
    """
    debugger = MapperDebugger(verbose=False)
    return debugger.run(
        sid=sid,
        question_paper_uuid=question_paper_uuid,
        subid=subid,
        roll_no=roll_no,
        question_numbers=question_numbers,
        dry_run=dry_run,
        diagram_detection_json=diagram_detection_json,
    )


# =====================================================================
# CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Debug Mapper — Diagnose QA mapping failures",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Debug all questions
  python debug_mapper.py --sid <SID> --uuid <UUID> --subid <SUBID> --roll <ROLL>

  # Debug only questions 3 and 7
  python debug_mapper.py --sid <SID> --uuid <UUID> --subid <SUBID> --roll <ROLL> --questions 3,7

  # Dry run (no LLM calls)
  python debug_mapper.py --sid <SID> --uuid <UUID> --subid <SUBID> --roll <ROLL> --dry-run

  # Save JSON report
  python debug_mapper.py --sid <SID> --uuid <UUID> --subid <SUBID> --roll <ROLL> --save-report
        """,
    )
    parser.add_argument("--sid", required=True, help="Session ID (UUID)")
    parser.add_argument("--uuid", required=True, help="Question Paper UUID")
    parser.add_argument("--subid", required=True, help="Subject ID (UUID)")
    parser.add_argument("--roll", required=True, help="Student roll number")
    parser.add_argument(
        "--questions",
        type=str,
        default=None,
        help="Comma-separated question numbers to debug (e.g. 3,7,12)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip LLM calls — only show embedding + spatial analysis",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Save detailed JSON report to debug_reports/ directory",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show additional details (spatial text, full similarity matrix)",
    )
    parser.add_argument(
        "--diagram-json",
        type=str,
        default=None,
        help="Path to diagram detection JSON file to match diagrams to questions",
    )

    args = parser.parse_args()

    # Parse question filter
    question_numbers = None
    if args.questions:
        try:
            question_numbers = [int(q.strip()) for q in args.questions.split(",")]
        except ValueError:
            print(f"{RED}Error: --questions must be comma-separated integers{RESET}")
            sys.exit(1)

    # Load diagram detection JSON if provided
    diagram_data = None
    if args.diagram_json:
        try:
            with open(args.diagram_json, "r") as f:
                diagram_data = json.load(f)
            print(f"{GREEN}Loaded diagram JSON: "
                  f"{len(diagram_data.get('diagrams', []))} diagrams{RESET}")
        except Exception as e:
            print(f"{RED}Error loading diagram JSON: {e}{RESET}")
            sys.exit(1)

    # Run diagnostic
    debugger = MapperDebugger(verbose=args.verbose)
    report = debugger.run(
        sid=args.sid,
        question_paper_uuid=args.uuid,
        subid=args.subid,
        roll_no=args.roll,
        question_numbers=question_numbers,
        dry_run=args.dry_run,
        diagram_detection_json=diagram_data,
    )

    # Save report if requested
    if args.save_report:
        os.makedirs("debug_reports", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"debug_reports/debug_{args.roll}_{timestamp}.json"
        with open(filename, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\n{GREEN}Report saved to: {filename}{RESET}")


if __name__ == "__main__":
    main()
