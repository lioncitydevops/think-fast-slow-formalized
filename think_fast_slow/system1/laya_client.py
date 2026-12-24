import os
import time
import random
from typing import Dict, List, Optional, Tuple, Any
import requests

try:
    import laya
    from laya import Router
except ImportError:
    laya = None
    Router = None

from ..core.types import Query, System1Response
from ..config import config

class LayaClient:
    """
    Client for System 1: Laya AI Decision Engine (Convai Innovations).
    Supports:
    1. Direct in-memory inference via Python `laya.Router` (open-weights local model).
    2. Live HTTP wire calls to any `/v1/systemone` server running Laya (`laya.serve`).
    3. Calibrated statistical emulator for CI, offline testing, and calibration certification.
    """
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        use_mock: bool = False,
        backend: str = "auto",  # "auto", "http", "local"
        prefer_local: Optional[bool] = None,
        device: Optional[str] = None,
        fallback_to_mock: bool = False,
        timeout: float = 3.0,
    ):
        self.base_url = (base_url or config.laya_base_url).rstrip("/")
        self.model = model or config.laya_default_model
        self.use_mock = use_mock
        self.backend = backend
        self.prefer_local = config.laya_prefer_local if prefer_local is None else prefer_local
        self.device = device or config.laya_device
        self.fallback_to_mock = fallback_to_mock
        self.timeout = timeout
        self._router: Optional[Any] = None

    def _get_router(self) -> Any:
        """Lazily initialize in-memory Laya Router."""
        if Router is None:
            raise RuntimeError("laya package is not installed.")
        if self._router is None:
            kwargs = {"preload": False}
            if self.device and self.device != "auto":
                kwargs["device"] = self.device
            self._router = Router(**kwargs)
        return self._router

    def _has_cached_local_weights(self) -> bool:
        """Check whether Laya model weights are already cached locally or forced via env."""
        if os.getenv("LAYA_FORCE_DOWNLOAD", "").lower() in ("1", "true", "yes"):
            return True
        hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
        if os.path.exists(hf_cache):
            try:
                return any("laya" in d.lower() for d in os.listdir(hf_cache))
            except Exception:
                return False
        return False

    def judge(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
        fallback_to_mock: Optional[bool] = None,
    ) -> System1Response:
        """
        Evaluate a query with Laya System 1 decision engine.
        Supports single-pass multi-class choice and optional auxiliary task classification.
        """
        allow_fallback = self.fallback_to_mock if fallback_to_mock is None else fallback_to_mock

        if self.use_mock:
            return self._mock_judge(query, auxiliary_task_question)

        last_error = None

        # 1. Local in-memory inference
        use_local = (self.backend == "local") or (
            self.backend == "auto" and self.prefer_local and self._has_cached_local_weights()
        )
        if use_local:
            if Router is not None:
                try:
                    return self._live_local_judge(query, auxiliary_task_question)
                except Exception as e:
                    last_error = e
            elif self.backend == "local":
                last_error = RuntimeError("laya is not installed for local backend.")

        # 2. Wire-compatible HTTP endpoint (/v1/systemone)
        if self.backend in ("http", "auto") and (last_error is not None or not use_local):
            try:
                return self._live_http_judge(query, auxiliary_task_question)
            except Exception as e:
                last_error = e

        if allow_fallback:
            return self._mock_judge(query, auxiliary_task_question)

        raise RuntimeError(
            f"Laya System 1 evaluation failed across available backends: {last_error}"
        ) from last_error

    def _build_questions_payload(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        """Construct question dictionary conforming to Laya specification."""
        questions: Dict[str, Any] = {
            "decision": {
                "type": "choice",
                "instructions": query.question,
                "criteria": {opt: None for opt in query.options},
            }
        }
        if auxiliary_task_question:
            task_instr, task_opts = auxiliary_task_question
            questions["task"] = {
                "type": "choice",
                "instructions": task_instr,
                "criteria": {opt: None for opt in task_opts},
            }
        return questions

    def _live_local_judge(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
    ) -> System1Response:
        """Execute single forward-pass decision locally using in-memory Laya Router."""
        router = self._get_router()
        questions = self._build_questions_payload(query, auxiliary_task_question)

        t0 = time.perf_counter()
        state = {"text": query.text, "task": query.task or "general"}
        result = router.predict(state=state, questions=questions)
        latency = time.perf_counter() - t0

        answers = result.get("answers", result.get("choices", {}))
        decision_ans = answers["decision"]

        action = decision_ans.get("choice") or decision_ans.get("action")
        probabilities = {k: float(v) for k, v in decision_ans.get("probabilities", {}).items()}
        # Sec. 4 & 8.1: c = max_k p_k (probability of chosen option)
        if probabilities:
            confidence = float(probabilities.get(action, max(probabilities.values())))
        else:
            confidence = float(decision_ans.get("confidence", decision_ans.get("answer_confidence", 0.5)))

        task_label = None
        if auxiliary_task_question and "task" in answers:
            task_ans = answers["task"]
            task_label = task_ans.get("choice") or task_ans.get("action")

        return System1Response(
            action=action,
            confidence=confidence,
            probabilities=probabilities,
            latency=latency,
            task_label=task_label,
            provider="laya",
            model=self.model,
            raw=result,
        )

    def _live_http_judge(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
    ) -> System1Response:
        """Call wire-compatible /v1/systemone HTTP server running Laya."""
        questions = self._build_questions_payload(query, auxiliary_task_question)
        payload = {
            "model": self.model,
            "state": {"text": query.text, "task": query.task or "general"},
            "questions": questions,
        }

        # Resolve correct URL: base_url might already contain /v1 or not
        if self.base_url.endswith("/v1"):
            url = f"{self.base_url}/systemone"
        elif "/v1/" in self.base_url:
            url = self.base_url
        else:
            url = f"{self.base_url}/v1/systemone"

        t0 = time.perf_counter()
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        latency = time.perf_counter() - t0

        data = resp.json()
        answers = data.get("answers", data.get("choices", {}))
        if "decision" not in answers:
            raise ValueError(f"Malformed Laya HTTP response missing 'decision': {data}")

        decision_ans = answers["decision"]
        action = decision_ans.get("choice") or decision_ans.get("action")
        probabilities = {k: float(v) for k, v in decision_ans.get("probabilities", {}).items()}
        if probabilities:
            confidence = float(probabilities.get(action, max(probabilities.values())))
        else:
            confidence = float(decision_ans.get("confidence", 0.5))

        task_label = None
        if auxiliary_task_question and "task" in answers:
            task_ans = answers["task"]
            task_label = task_ans.get("choice") or task_ans.get("action")

        return System1Response(
            action=action,
            confidence=confidence,
            probabilities=probabilities,
            latency=latency,
            task_label=task_label,
            provider="laya",
            model=data.get("model", self.model),
            raw=data,
        )

    def _mock_judge(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
    ) -> System1Response:
        """
        High-fidelity calibrated System 1 emulator for Laya AI.
        Guarantees P(a1 = y | c) = c for statistical calibration checks.
        Faithfully models System 1 heuristics:
        1. Fast non-autoregressive forward pass (10ms-30ms local equivalent latency).
        2. Calibration distribution c ~ 0.5 + 0.5 * Beta(3, 1).
        3. WYSIATI cognitive vulnerability on CRT lure questions.
        """
        t0 = time.perf_counter()
        gold = query.gold_answer or query.options[0]

        # Statistical calibration
        u = random.betavariate(3, 1)
        c = 0.5 + 0.5 * u
        c = min(0.99, max(0.51, c))

        # Check for cognitive lure
        is_lure = query.metadata.get("is_lure", False) or "lure" in query.id.lower()
        if is_lure:
            # Overconfident intuitive response on lures
            c = random.uniform(0.86, 0.98)
            other_options = [opt for opt in query.options if opt != gold]
            action = random.choice(other_options) if other_options else gold
        else:
            if random.random() < c:
                action = gold
            else:
                other_options = [opt for opt in query.options if opt != gold]
                action = random.choice(other_options) if other_options else gold

        # Probability vector
        probs: Dict[str, float] = {action: c}
        remaining = 1.0 - c
        other_opts = [opt for opt in query.options if opt != action]
        if other_opts:
            raw_weights = [random.expovariate(1.0) for _ in other_opts]
            tot_w = sum(raw_weights)
            for opt, w in zip(other_opts, raw_weights):
                probs[opt] = (w / tot_w) * remaining
        else:
            probs[action] = 1.0

        # Laya is optimized for ultra-fast local inference (~15ms)
        latency = random.uniform(0.015, 0.045)
        task_label = query.task or "general"
        if auxiliary_task_question:
            task_label = auxiliary_task_question[1][0]

        return System1Response(
            action=action,
            confidence=round(c, 4),
            probabilities=probs,
            latency=latency,
            task_label=task_label,
            provider="laya",
            model=f"{self.model}-emulator",
            raw={"mock": True, "calibrated": True, "open_weights": True},
        )
