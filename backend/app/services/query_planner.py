"""Stage 1: Adaptive Query Router and Multi-Hop Query Decomposer."""

from __future__ import annotations

from app.schemas.pipeline import PipelineConfig, QueryPlan
from app.services.llm_client import GeminiClient, LLMCallMetrics

_PLANNER_SYSTEM_PROMPT = """You are an expert RAG Query Planner and Multi-Hop Decomposer.
Analyze the user's question and output a structured JSON plan with:
1. `query_type`:
   - "SIMPLE_FACT": Single concept, formula, constant, or definition answerable from one passage.
   - "MULTI_HOP_REASONING": Requires combining two or more distinct concepts, mechanisms, or documents.
   - "COMPARISON": Compares or contrasts two or more methods, models, or architectures.
   - "OUT_OF_SCOPE": Clearly unrelated to technical/academic documents or asking for unavailable external data.
2. `reasoning`: One concise sentence explaining why this classification and decomposition was chosen.
3. `sub_queries`:
   - For SIMPLE_FACT or OUT_OF_SCOPE: exactly 1 crisp search query preserving technical terms, acronyms, and numbers.
   - For MULTI_HOP_REASONING or COMPARISON: 2 to 3 focused, self-contained sub-queries targeting each distinct concept or entity separately so hybrid retrieval fetches evidence for every hop.

Preserve exact technical identifiers (e.g., NF4, GQA, PagedAttention, k1, b, RRF, RoPE, SwiGLU, DPO, GRPO, AWQ, GPTQ, RAGAS, FActScore). Never fabricate facts."""


class QueryPlanner:
    """Classifies query complexity and decomposes multi-hop / comparison queries."""

    def __init__(self, llm_client: GeminiClient) -> None:
        self.llm = llm_client

    async def plan(
        self, query: str, config: PipelineConfig
    ) -> tuple[QueryPlan, LLMCallMetrics | None]:
        """Produce a QueryPlan; bypasses LLM when query decomposition is disabled."""
        cleaned = query.strip()
        if not config.use_query_decomposition:
            return (
                QueryPlan(
                    query_type="SIMPLE_FACT",
                    reasoning="Query decomposition disabled; using original query directly.",
                    sub_queries=[cleaned],
                ),
                None,
            )

        prompt = f"User Question:\n{cleaned}\n\nProduce the structured QueryPlan JSON."
        plan, metrics = await self.llm.generate_structured(
            prompt=prompt,
            response_schema=QueryPlan,
            system_instruction=_PLANNER_SYSTEM_PROMPT,
            model=self.llm.fast_model,
            temperature=0.0,
            max_output_tokens=512,
        )

        # Ensure non-empty unique sub-queries (max 3)
        deduped: list[str] = []
        seen: set[str] = set()
        for sq in plan.sub_queries:
            norm = sq.strip()
            if norm and norm.lower() not in seen:
                deduped.append(norm)
                seen.add(norm.lower())
        if not deduped:
            deduped = [cleaned]
        plan.sub_queries = deduped[:3]
        return plan, metrics
