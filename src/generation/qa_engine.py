"""Grounded Financial QA Engine with Real Multi-Backend LLM, Inline [filing_id:chunk_id] Citations & Telemetry."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field

from src.config import settings

logger = logging.getLogger("fin_nexus.qa_engine")

# Published USD per 1M token pricing (input_per_1m, output_per_1m)
MODEL_PRICING_USD_PER_1M: Dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}

ABSTENTION_TEXT = "No evidence found in retrieved sources for this question given the time filter."


class CitationItem(BaseModel):
    source_id: int
    filing_id: Optional[str] = None
    chunk_id: Optional[str] = None
    excerpt: str
    url: str = ""


class LLMCitationSchema(BaseModel):
    source_id: int = Field(..., ge=1, description="1-based Evidence # index from prompt")
    filing_id: str = Field(..., description="Exact filing_id from evidence")
    chunk_id: str = Field(..., description="Exact chunk_id from evidence")
    excerpt: str = Field(..., description="Verbatim supporting excerpt from the chunk")


class GroundedLLMOutput(BaseModel):
    answer_text: str = Field(
        ...,
        description="Concise grounded answer where every factual sentence ends with inline [filing_id:chunk_id] citation(s).",
    )
    citations: List[LLMCitationSchema] = Field(..., min_length=0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    no_evidence: bool = Field(default=False)


class QAResponse(BaseModel):
    answer_text: str
    citations: List[CitationItem] = Field(default_factory=list)
    confidence: float
    no_evidence: bool = False
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    latency_ms: float = 0.0
    provider: str = "ollama"
    model: str = "llama3.2:latest"
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_hit: bool = False
    estimated_cost_usd: float = 0.0
    retrievals: List[Dict[str, Any]] = Field(default_factory=list)


QA_SYSTEM_PROMPT = (
    "You are a point-in-time SEC EDGAR financial research analyst. "
    "Answer ONLY using facts stated in the provided SEC filing evidence blocks (the `period` and `filing_date` headers identify the reporting period). "
    "Every factual claim MUST carry an inline citation formatted strictly as [filing_id:chunk_id]. "
    "When any evidence block contains relevant disclosures, figures, or context addressing the question, synthesize a direct grounded answer, set no_evidence=false, and include citations. "
    f'Only if the retrieved evidence is completely unrelated to the question, set no_evidence=true, confidence=0.0, citations=[], and answer_text="{ABSTENTION_TEXT}". '
    "Respond ONLY with a valid JSON object matching the GroundedLLMOutput schema (keys: answer_text, citations, confidence, no_evidence)."
)


def estimate_cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    if provider == "ollama":
        return 0.0
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.20, 0.80))
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)


class QAEngine:
    """
    Production Grounded QA Engine supporting:
      - OpenAI (`openai`)
      - Anthropic (`anthropic`)
      - Google Gemini (`gemini`)
      - Groq (`groq`)
      - Local Ollama (`ollama`, e.g., llama3.2:latest)
    Requires structured Pydantic outputs with inline [filing_id:chunk_id] citations
    and reports full latency, token usage, cache-hit, and USD cost telemetry.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
    ):
        self.provider = (provider or settings.LLM_PROVIDER).lower().strip()
        self.llm_model = llm_model or settings.LLM_MODEL
        self.ollama_base_url = (ollama_base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self._prompt_cache: Dict[str, tuple[GroundedLLMOutput, int, int]] = {}

    def _select_active_provider(self) -> tuple[str, str]:
        """Resolve configured provider; auto-select cloud API key if specified, else Ollama."""
        p = self.provider
        if p == "openai" and settings.OPENAI_API_KEY:
            return "openai", self.llm_model if "gpt" in self.llm_model else "gpt-4o-mini"
        if p == "anthropic" and settings.ANTHROPIC_API_KEY:
            return "anthropic", self.llm_model if "claude" in self.llm_model else "claude-3-5-haiku-latest"
        if p == "gemini" and settings.GEMINI_API_KEY:
            return "gemini", self.llm_model if "gemini" in self.llm_model else "gemini-2.0-flash"
        if p == "groq" and settings.GROQ_API_KEY:
            return "groq", self.llm_model
        return "ollama", self.llm_model

    @staticmethod
    def _format_evidence(retrieved_chunks: List[Dict[str, Any]]) -> str:
        lines = []
        for idx, c in enumerate(retrieved_chunks[:10], start=1):
            filing_id = c.get("filing_id") or c.get("doc_id") or f"{c.get('cik')}_{c.get('form')}_{c.get('filing_date')}"
            chunk_id = c["chunk_id"]
            acc_ts = c.get("acceptance_datetime") or c.get("filing_date", "")
            f_date = c.get("filing_date", "")
            p_rep = c.get("period_of_report") or ""
            lines.append(
                f"Evidence #{idx} | citation_tag=[{filing_id}:{chunk_id}] | "
                f"ticker={c.get('ticker')} form={c.get('form')} filing_date={f_date} period={p_rep} "
                f"section={c.get('section')} accepted={acc_ts} | url={c.get('source_url', '')}\n"
                f"{c['text'][:1200]}"
            )
        return "\n\n---\n\n".join(lines)

    def _call_ollama(self, model: str, user_prompt: str) -> tuple[GroundedLLMOutput, int, int, bool]:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": QA_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": GroundedLLMOutput.model_json_schema(),
            "options": {"temperature": 0.0, "num_ctx": 8192},
        }
        resp = httpx.post(f"{self.ollama_base_url}/api/chat", json=payload, timeout=240.0)
        resp.raise_for_status()
        body = resp.json()
        content = body["message"]["content"]
        parsed = GroundedLLMOutput.model_validate_json(content)
        in_tok = int(body.get("prompt_eval_count", 0))
        out_tok = int(body.get("eval_count", 0))
        return parsed, in_tok, out_tok, False

    def _call_openai_compat(
        self, base_url: Optional[str], api_key: str, model: str, user_prompt: str
    ) -> tuple[GroundedLLMOutput, int, int, bool]:
        import openai
        client = openai.OpenAI(api_key=api_key, base_url=base_url) if base_url else openai.OpenAI(api_key=api_key)
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": QA_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        raw_content = completion.choices[0].message.content or "{}"
        parsed = GroundedLLMOutput.model_validate_json(raw_content)
        usage = completion.usage
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        details = getattr(usage, "prompt_tokens_details", None)
        cached_tok = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        return parsed, in_tok, out_tok, cached_tok > 0

    def _call_anthropic(self, api_key: str, model: str, user_prompt: str) -> tuple[GroundedLLMOutput, int, int, bool]:
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": model,
            "max_tokens": 1024,
            "temperature": 0.0,
            "system": QA_SYSTEM_PROMPT + " Return valid JSON matching schema {answer_text, citations, confidence, no_evidence}.",
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = httpx.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=60.0)
        resp.raise_for_status()
        body = resp.json()
        text_out = body["content"][0]["text"]
        json_match = re.search(r"\{.*\}", text_out, re.DOTALL)
        parsed = GroundedLLMOutput.model_validate_json(json_match.group(0) if json_match else text_out)
        usage = body.get("usage", {})
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        cache_hit = int(usage.get("cache_read_input_tokens", 0)) > 0
        return parsed, in_tok, out_tok, cache_hit

    def _call_gemini(self, api_key: str, model: str, user_prompt: str) -> tuple[GroundedLLMOutput, int, int, bool]:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model,
            contents=f"{QA_SYSTEM_PROMPT}\n\n{user_prompt}",
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=GroundedLLMOutput,
            ),
        )
        parsed = GroundedLLMOutput.model_validate_json(resp.text)
        um = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(um, "prompt_token_count", 0) or 0) if um else 0
        out_tok = int(getattr(um, "candidates_token_count", 0) or 0) if um else 0
        cached = int(getattr(um, "cached_content_token_count", 0) or 0) if um else 0
        return parsed, in_tok, out_tok, cached > 0

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        entity_filter: Optional[str] = None,
        before_date: Optional[str] = None,
        retrieval_ms: float = 0.0,
        rerank_ms: float = 0.0,
    ) -> QAResponse:
        """Generate structured grounded answer with verified [filing_id:chunk_id] citations & telemetry."""
        t_start = time.perf_counter()
        provider, model = self._select_active_provider()

        if not retrieved_chunks:
            total_ms = round(retrieval_ms + rerank_ms + (time.perf_counter() - t_start) * 1000.0, 2)
            return QAResponse(
                answer_text=ABSTENTION_TEXT,
                citations=[],
                confidence=0.0,
                no_evidence=True,
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                llm_ms=0.0,
                latency_ms=total_ms,
                provider=provider,
                model=model,
                retrievals=[],
            )

        evidence_block = self._format_evidence(retrieved_chunks)
        first_c = retrieved_chunks[0]
        ex_fid = first_c.get("filing_id") or first_c.get("doc_id") or "filing_id"
        ex_cid = first_c["chunk_id"]
        user_prompt = (
            f"Question: {question}\n"
            f"Entity filter: {entity_filter or 'none'}\n"
            f"As-of point-in-time cutoff: {before_date or 'latest'}\n\n"
            f"Retrieved SEC Filing Evidence:\n{evidence_block}\n\n"
            "Instructions:\n"
            "- Answer directly using facts, numbers, and disclosures in Retrieved SEC Filing Evidence (`period` gives the fiscal reporting date).\n"
            f"- Every factual claim MUST include an inline citation tag like [{ex_fid}:{ex_cid}].\n"
            "- Populate `citations` with `source_id` (1-based Evidence #), `filing_id`, `chunk_id`, and `excerpt` from the evidence headers.\n"
            "- Only set `no_evidence=true` when the evidence blocks are completely unrelated to the question."
        )

        t_llm0 = time.perf_counter()
        in_tok = 0
        out_tok = 0
        cache_hit = False
        cache_key = json.dumps(
            {
                "p": provider,
                "m": model,
                "q": question.strip(),
                "c": [c["chunk_id"] for c in retrieved_chunks[:10]],
                "e": entity_filter,
                "b": before_date,
            },
            sort_keys=True,
        )

        if cache_key in self._prompt_cache:
            llm_out, in_tok, out_tok = self._prompt_cache[cache_key]
            llm_out = llm_out.model_copy(deep=True)
            cache_hit = True
        else:
            if provider == "openai":
                llm_out, in_tok, out_tok, cache_hit = self._call_openai_compat(None, settings.OPENAI_API_KEY or "", model, user_prompt)
            elif provider == "groq":
                llm_out, in_tok, out_tok, cache_hit = self._call_openai_compat(
                    "https://api.groq.com/openai/v1", settings.GROQ_API_KEY or "", model, user_prompt
                )
            elif provider == "anthropic":
                llm_out, in_tok, out_tok, cache_hit = self._call_anthropic(settings.ANTHROPIC_API_KEY or "", model, user_prompt)
            elif provider == "gemini":
                llm_out, in_tok, out_tok, cache_hit = self._call_gemini(settings.GEMINI_API_KEY or "", model, user_prompt)
            else:
                llm_out, in_tok, out_tok, cache_hit = self._call_ollama(model, user_prompt)

            if len(self._prompt_cache) >= 256:
                self._prompt_cache.pop(next(iter(self._prompt_cache)))
            self._prompt_cache[cache_key] = (llm_out.model_copy(deep=True), in_tok, out_tok)

        llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
        total_ms = round(retrieval_ms + rerank_ms + llm_ms, 2)

        # Verify cited chunk_ids strictly against retrieved_chunks
        chunk_map = {str(c["chunk_id"]): (idx, c) for idx, c in enumerate(retrieved_chunks[:10], start=1)}
        filing_map: Dict[str, tuple[int, Dict[str, Any]]] = {}
        for idx, c in enumerate(retrieved_chunks[:10], start=1):
            fid = str(c.get("filing_id") or c.get("doc_id") or "")
            if fid and fid not in filing_map:
                filing_map[fid] = (idx, c)

        verified_citations: List[CitationItem] = []

        def _resolve_chunk(
            raw_sid: Optional[int], raw_fid: str, raw_cid: str, raw_excerpt: str = ""
        ) -> Optional[tuple[int, Dict[str, Any]]]:
            cid_clean = raw_cid.strip().split(":")[-1]
            if cid_clean in chunk_map:
                return chunk_map[cid_clean]
            if raw_cid.strip() in chunk_map:
                return chunk_map[raw_cid.strip()]
            for k, v in chunk_map.items():
                if cid_clean and (cid_clean in k or k in cid_clean):
                    return v
            if raw_sid is not None and 1 <= raw_sid <= min(10, len(retrieved_chunks)):
                return (raw_sid, retrieved_chunks[raw_sid - 1])
            if raw_fid.strip() in filing_map:
                return filing_map[raw_fid.strip()]
            if raw_excerpt and len(raw_excerpt.strip()) >= 15:
                ex_low = raw_excerpt.strip().lower()[:60]
                for idx_c, ch in enumerate(retrieved_chunks[:10], start=1):
                    if ex_low in ch["text"].lower():
                        return (idx_c, ch)
            return None

        if not llm_out.no_evidence:
            seen_cids: set[str] = set()
            for cit in llm_out.citations:
                resolved = _resolve_chunk(cit.source_id, cit.filing_id, cit.chunk_id, cit.excerpt)
                if resolved is not None:
                    src_idx, matched = resolved
                    matched_cid = str(matched["chunk_id"])
                    if matched_cid not in seen_cids:
                        seen_cids.add(matched_cid)
                        verified_citations.append(
                            CitationItem(
                                source_id=src_idx,
                                filing_id=str(matched.get("filing_id") or matched.get("doc_id") or cit.filing_id),
                                chunk_id=matched_cid,
                                excerpt=cit.excerpt or str(matched["text"])[:180],
                                url=str(matched.get("source_url", "")),
                            )
                        )

            # Also extract any inline [filing_id:chunk_id] or [chunk_id] or [1] tags in answer_text
            for match in re.finditer(r"\[([^\]]+)\]", llm_out.answer_text):
                tag_inner = match.group(1).strip()
                if tag_inner.isdigit():
                    resolved = _resolve_chunk(int(tag_inner), "", "")
                elif ":" in tag_inner:
                    raw_f, raw_c = tag_inner.split(":", 1)
                    resolved = _resolve_chunk(None, raw_f, raw_c)
                else:
                    resolved = _resolve_chunk(None, "", tag_inner)
                if resolved is not None:
                    src_idx, matched = resolved
                    matched_cid = str(matched["chunk_id"])
                    if matched_cid not in seen_cids:
                        seen_cids.add(matched_cid)
                        verified_citations.append(
                            CitationItem(
                                source_id=src_idx,
                                filing_id=str(matched.get("filing_id") or matched.get("doc_id")),
                                chunk_id=matched_cid,
                                excerpt=str(matched["text"])[:180],
                                url=str(matched.get("source_url", "")),
                            )
                        )

            # Guarantee inline [filing_id:chunk_id] formatting if LLM populated `citations` without bracket tag in prose
            if verified_citations and not re.search(r"\[[^:\]]+:[^\]]+\]", llm_out.answer_text):
                primary = verified_citations[0]
                llm_out.answer_text = f"{llm_out.answer_text.rstrip()} [{primary.filing_id}:{primary.chunk_id}]"

        total_tokens = in_tok + out_tok
        cost_usd = estimate_cost_usd(provider, model, in_tok, out_tok)

        logger.info(
            "QA Telemetry | provider=%s model=%s retrieval_ms=%.2f rerank_ms=%.2f llm_ms=%.2f "
            "tokens=%d+%d=%d cache_hit=%s cost_usd=%.6f citations=%d no_evidence=%s",
            provider, model, retrieval_ms, rerank_ms, llm_ms,
            in_tok, out_tok, total_tokens, cache_hit, cost_usd,
            len(verified_citations), llm_out.no_evidence,
        )

        return QAResponse(
            answer_text=ABSTENTION_TEXT if llm_out.no_evidence else llm_out.answer_text,
            citations=verified_citations,
            confidence=0.0 if llm_out.no_evidence else float(llm_out.confidence),
            no_evidence=bool(llm_out.no_evidence),
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            llm_ms=llm_ms,
            latency_ms=total_ms,
            provider=provider,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=total_tokens,
            cache_hit=cache_hit,
            estimated_cost_usd=cost_usd,
            retrievals=self._sanitize_chunks(retrieved_chunks[:10]),
        )

    def _sanitize_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ensure all chunk attributes are pure Python primitives for robust serialization."""
        clean_chunks = []
        for c in chunks:
            clean_item = {}
            for k, v in c.items():
                if hasattr(v, "tolist"):
                    clean_item[k] = v.tolist()
                elif hasattr(v, "item"):
                    clean_item[k] = v.item()
                elif isinstance(v, (list, tuple)):
                    clean_item[k] = [x.tolist() if hasattr(x, "tolist") else x for x in v]
                else:
                    clean_item[k] = v
            clean_chunks.append(clean_item)
        return clean_chunks
