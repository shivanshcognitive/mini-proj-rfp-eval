"""
validation_tool.py
Validation Tool: parses the raw LLM JSON string, checks it against a strict
schema, fills in missing criteria, clips out-of-range scores, and records
warnings. This is the ONLY place malformed LLM output gets fixed -- once
data passes through here, ranking_tool.py can trust it completely.
"""

import json
from typing import List, Optional
from pydantic import BaseModel, ValidationError, field_validator


class CriterionResult(BaseModel):
    criterion_id: int
    score: float
    max_score: float
    justification: str = ""
    evidence: str = ""

    @field_validator("score")
    @classmethod
    def score_non_negative(cls, v):
        return max(0.0, v)


class LLMScorecard(BaseModel):
    supplier_name: str
    criteria: List[CriterionResult]
    risks: Optional[List[str]] = []
    overall_summary: Optional[str] = ""


def validate_and_normalize(raw_json: str, active_criteria: list, supplier_name: str):
    """
    Returns (normalized_criteria: list[dict], warnings: list[str])

    normalized_criteria has exactly one entry per active criterion, with:
      criterion_id, name, weight, max_score, score (clipped 0..max_score),
      justification, evidence
    """
    warnings = []
    parsed_map = {}  # criterion_id -> CriterionResult

    # --- Step 1: parse JSON safely ---
    try:
        # Strip accidental markdown fences some LLMs add
        cleaned = raw_json.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
        data = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError) as e:
        warnings.append(f"Could not parse LLM JSON output ({e}). "
                         f"All criteria defaulted to 0.")
        data = {"supplier_name": supplier_name, "criteria": [], "risks": [], "overall_summary": ""}

    # --- Step 2: schema validation ---
    try:
        scorecard = LLMScorecard(**data)
        for cr in scorecard.criteria:
            parsed_map[cr.criterion_id] = cr
    except ValidationError as e:
        warnings.append(f"Schema validation issues: {e.error_count()} field error(s) "
                         f"detected; affected entries were skipped.")
        # Best-effort: pull whatever criteria entries do individually validate
        for item in data.get("criteria", []):
            try:
                cr = CriterionResult(**item)
                parsed_map[cr.criterion_id] = cr
            except (ValidationError, TypeError):
                continue

    # --- Step 3: reconcile against the active criteria list (source of truth) ---
    normalized = []
    for c in active_criteria:
        cid = c["criterion_id"]
        max_score = c["max_score"]

        if cid in parsed_map:
            cr = parsed_map[cid]
            score = cr.score
            justification = cr.justification
            evidence = cr.evidence

            # clip out-of-range scores
            if score > max_score:
                warnings.append(
                    f'"{c["name"]}": LLM score {score} exceeded max_score '
                    f"{max_score}; clipped to {max_score}."
                )
                score = max_score
            if cr.max_score != max_score:
                warnings.append(
                    f'"{c["name"]}": LLM reported max_score {cr.max_score}, '
                    f"expected {max_score}; using configured max_score."
                )
        else:
            warnings.append(
                f'"{c["name"]}": missing from LLM output; defaulted to 0 '
                f"and flagged for manual review."
            )
            score = 0.0
            justification = "MISSING - not returned by LLM"
            evidence = ""

        normalized.append({
            "criterion_id": cid,
            "name": c["name"],
            "weight": c["weight"],
            "max_score": max_score,
            "score": round(score, 2),
            "justification": justification,
            "evidence": evidence,
        })

    return normalized, warnings
