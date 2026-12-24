import time
from typing import Dict, List, Optional, Tuple, Any
from .jev_client import JevClient
from .laya_client import LayaClient
from ..core.types import Query, System1Response

class EnsembleSystem1Client:
    """
    Ensemble System 1 Client: Combines TypeSafe Jev (Cloud) and Laya AI (Local/Open-Weights).
    Provides:
    1. 'average': Blends probability vectors: p_ens = 0.5 * p_jev + 0.5 * p_laya.
    2. 'highest_confidence': Chooses whichever model has higher calibrated confidence.
    3. 'agreement_gate': Signals agreement or disagreement between the two fast decision models.
    4. 'fallback': Calls Jev first; on timeout/failure seamlessly falls back to Laya (or vice versa).
    """
    def __init__(
        self,
        jev_client: Optional[JevClient] = None,
        laya_client: Optional[LayaClient] = None,
        strategy: str = "average",  # "average", "highest_confidence", "fallback"
        use_mock: bool = False,
        primary: str = "jev",       # primary model for fallback strategy
    ):
        self.jev = jev_client or JevClient(use_mock=use_mock, fallback_to_mock=True)
        self.laya = laya_client or LayaClient(use_mock=use_mock, fallback_to_mock=True)
        self.strategy = strategy
        self.use_mock = use_mock
        self.primary = primary

    def judge(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
        fallback_to_mock: Optional[bool] = None,
    ) -> System1Response:
        t0 = time.perf_counter()

        if self.strategy == "fallback":
            return self._execute_fallback(query, auxiliary_task_question, fallback_to_mock)

        # Run both System 1 models
        r_jev = self.jev.judge(query, auxiliary_task_question, fallback_to_mock=fallback_to_mock)
        r_laya = self.laya.judge(query, auxiliary_task_question, fallback_to_mock=fallback_to_mock)
        latency = max(time.perf_counter() - t0, max(r_jev.latency, r_laya.latency))

        agreement = (r_jev.action == r_laya.action)

        if self.strategy == "highest_confidence":
            chosen = r_jev if r_jev.confidence >= r_laya.confidence else r_laya
            return System1Response(
                action=chosen.action,
                confidence=chosen.confidence,
                probabilities=chosen.probabilities,
                latency=latency,
                task_label=chosen.task_label or r_jev.task_label or r_laya.task_label,
                provider="ensemble",
                model=f"ensemble-highest({r_jev.model},{r_laya.model})",
                raw={
                    "strategy": "highest_confidence",
                    "agreement": agreement,
                    "jev": {"action": r_jev.action, "confidence": r_jev.confidence},
                    "laya": {"action": r_laya.action, "confidence": r_laya.confidence},
                },
            )

        # Default strategy: "average" (barycentric probability blending)
        all_options = set(r_jev.probabilities.keys()).union(set(r_laya.probabilities.keys()))
        if not all_options:
            all_options = set(query.options)

        p_ens: Dict[str, float] = {}
        for opt in all_options:
            p_j = r_jev.probabilities.get(opt, 0.0)
            p_l = r_laya.probabilities.get(opt, 0.0)
            p_ens[opt] = 0.5 * (p_j + p_l)

        # Normalize to avoid floating point precision drift
        tot = sum(p_ens.values()) or 1.0
        p_ens = {k: round(v / tot, 4) for k, v in p_ens.items()}

        best_action = max(p_ens.items(), key=lambda item: item[1])[0]
        best_conf = p_ens[best_action]

        return System1Response(
            action=best_action,
            confidence=best_conf,
            probabilities=p_ens,
            latency=latency,
            task_label=r_jev.task_label or r_laya.task_label,
            provider="ensemble",
            model=f"ensemble-avg({r_jev.model},{r_laya.model})",
            raw={
                "strategy": "average",
                "agreement": agreement,
                "jev": {"action": r_jev.action, "confidence": r_jev.confidence},
                "laya": {"action": r_laya.action, "confidence": r_laya.confidence},
            },
        )

    def _execute_fallback(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
        fallback_to_mock: Optional[bool] = None,
    ) -> System1Response:
        first = self.jev if self.primary == "jev" else self.laya
        second = self.laya if self.primary == "jev" else self.jev

        try:
            return first.judge(query, auxiliary_task_question, fallback_to_mock=False)
        except Exception:
            resp = second.judge(query, auxiliary_task_question, fallback_to_mock=fallback_to_mock)
            resp.provider = f"ensemble-fallback({resp.provider})"
            return resp
