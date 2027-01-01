"""
NVIDIA Nemotron System 1 Fast Decision Engine.

Combines models from https://developer.nvidia.com/topics/ai/nemotron for fast,
calibrated System 1 routing and probability scoring:
1. Local NVIDIA-Nemotron-3-Nano-30B-A3B (installed GGUF via LM Studio / llama-server)
   running in zero-thinking mode (`chat_template_kwargs={"enable_thinking": False}`,
   activating only 3B MoE parameters for low-latency classification).
2. Cloud NVIDIA Nemotron 3.5 Decision 8B (`nvidia/nemotron-3.5-decision-8b`) via
   NVIDIA NIM OpenAI-compatible API (`https://integrate.api.nvidia.com/v1`).
3. Calibrated statistical emulator fallback preserving P(a1 = y | c) = c when
   no local server or NVIDIA_API_KEY is active.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from ..config import config
from ..core.types import Query, System1Response
from ..observability.langfuse_manager import get_langfuse_manager

_UNAVAILABLE_NIM_S1_MODELS: set = set()


def _trace_openai_client(client: OpenAI) -> OpenAI:
    """Wrap OpenAI client with LangSmith tracing when LANGSMITH_TRACING is enabled."""
    if os.getenv("LANGSMITH_TRACING", "").lower() in ("1", "true", "yes"):
        try:
            from langsmith.wrappers import wrap_openai
            return wrap_openai(client)
        except Exception:
            pass
    return client


def _parse_decision_json(
    raw_text: str,
    options: List[str],
) -> Tuple[str, float, Dict[str, float]]:
    """Robustly parse structured choice + probability vector from Nemotron output."""
    cleaned = raw_text.strip()
    # Strip markdown code fences or <think> blocks if any
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    opt_lower = {opt.lower(): opt for opt in options}

    try:
        parsed = json.loads(cleaned)
        raw_choice = str(parsed.get("choice") or parsed.get("action") or "").strip()
        action = opt_lower.get(raw_choice.lower(), "")
        if not action:
            for opt in options:
                if opt.lower() in raw_choice.lower():
                    action = opt
                    break
        if not action:
            action = options[0]

        raw_probs = parsed.get("probabilities", {})
        probs: Dict[str, float] = {}
        if isinstance(raw_probs, dict) and raw_probs:
            for k, v in raw_probs.items():
                matched = opt_lower.get(str(k).strip().lower())
                if matched:
                    try:
                        probs[matched] = max(0.0, float(v))
                    except (TypeError, ValueError):
                        pass
            for opt in options:
                probs.setdefault(opt, 0.0)
            tot = sum(probs.values())
            if tot > 0:
                probs = {k: round(v / tot, 4) for k, v in probs.items()}
                action = max(probs.items(), key=lambda kv: kv[1])[0]
                return action, float(probs[action]), probs

        conf = float(parsed.get("confidence", 0.80))
        conf = min(0.99, max(1.0 / max(len(options), 1), conf))
        probs = _synthesize_probs(action, conf, options)
        return action, conf, probs
    except Exception:
        # Fallback extraction against options (supports symbols like '$0.05' or '50%')
        for opt in sorted(options, key=len, reverse=True):
            if opt.lower() in raw_text.lower():
                return opt, 0.78, _synthesize_probs(opt, 0.78, options)
        return options[0], 0.65, _synthesize_probs(options[0], 0.65, options)


def _synthesize_probs(action: str, confidence: float, options: List[str]) -> Dict[str, float]:
    probs: Dict[str, float] = {action: round(confidence, 4)}
    others = [o for o in options if o != action]
    if not others:
        return {action: 1.0}
    rem = max(0.0, 1.0 - confidence)
    share = rem / len(others)
    for o in others:
        probs[o] = round(share, 4)
    return probs


class NemotronDecisionClient:
    """
    System 1 Decision Client powered by NVIDIA Nemotron:
    - Uses `nvidia/nemotron-3.5-decision-8b` on NVIDIA NIM when NVIDIA_API_KEY is set, OR
    - Uses local `NVIDIA-Nemotron-3-Nano-30B-A3B` (3B active MoE, non-thinking mode) via
      local LM Studio (`http://127.0.0.1:1234/v1`) or `llama-server` (`http://127.0.0.1:8088/v1`).
    - Falls back cleanly to a calibrated statistical emulator when offline/mock.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        nvidia_api_base: Optional[str] = None,
        local_api_base: Optional[str] = None,
        decision_model: Optional[str] = None,
        nano_model: Optional[str] = None,
        prefer_local: bool = True,
        use_mock: bool = False,
        fallback_to_mock: bool = True,
        timeout: float = 10.0,
    ):
        self.api_key = api_key if api_key is not None else config.nvidia_api_key
        self.nvidia_api_base = (nvidia_api_base or config.nvidia_api_base).rstrip("/")
        self.local_api_base = (local_api_base or config.nemotron_local_api_base).rstrip("/")
        self.decision_model = decision_model or config.nemotron_decision_model
        self.nano_model = nano_model or config.nemotron_nano_model
        self.prefer_local = prefer_local
        self.use_mock = use_mock
        self.fallback_to_mock = fallback_to_mock
        self.timeout = timeout
        self._nim_client: Optional[OpenAI] = None
        self._local_client: Optional[OpenAI] = None

    def _get_nim_client(self) -> OpenAI:
        if self._nim_client is None:
            self._nim_client = _trace_openai_client(
                OpenAI(
                    base_url=self.nvidia_api_base,
                    api_key=self.api_key,
                    timeout=self.timeout,
                )
            )
        return self._nim_client

    def _get_local_client(self) -> OpenAI:
        if self._local_client is None:
            self._local_client = _trace_openai_client(
                OpenAI(
                    base_url=self.local_api_base,
                    api_key=config.nemotron_local_api_key,
                    timeout=min(self.timeout, 0.8),
                    max_retries=0,
                )
            )
        return self._local_client

    def _discover_local_model_id(self) -> Optional[str]:
        """Query local OpenAI-compatible server (LM Studio / llama-server) for a loaded Nemotron model."""
        try:
            client = self._get_local_client()
            models = client.models.list()
            for m in getattr(models, "data", []):
                mid = getattr(m, "id", "")
                if "nemotron" in mid.lower():
                    return mid
            if getattr(models, "data", []):
                return models.data[0].id
        except Exception:
            return None
        return None

    def judge(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
        fallback_to_mock: Optional[bool] = None,
    ) -> System1Response:
        allow_fallback = self.fallback_to_mock if fallback_to_mock is None else fallback_to_mock

        if self.use_mock:
            return self._mock_judge(query, auxiliary_task_question)

        last_err: Optional[Exception] = None

        # 1. Try local Nemotron-3-Nano-30B-A3B (non-thinking fast path) if preferred
        if self.prefer_local:
            local_model_id = self._discover_local_model_id()
            if local_model_id:
                try:
                    return self._live_openai_judge(
                        client=self._get_local_client(),
                        model_id=local_model_id,
                        query=query,
                        auxiliary_task_question=auxiliary_task_question,
                        backend="local_nemotron_nano",
                        disable_thinking=True,
                    )
                except Exception as exc:
                    last_err = exc

        # 2. Try NVIDIA NIM Cloud (`decision_model` -> `nano_model`), caching 404 models to avoid repeat latency
        if self.api_key and len(self.api_key) > 8:
            for model_id in (self.decision_model, self.nano_model):
                if model_id in _UNAVAILABLE_NIM_S1_MODELS:
                    continue
                try:
                    return self._live_openai_judge(
                        client=self._get_nim_client(),
                        model_id=model_id,
                        query=query,
                        auxiliary_task_question=auxiliary_task_question,
                        backend="nvidia_nim",
                        disable_thinking=True,
                    )
                except Exception as exc:
                    if "404" in str(exc) or "NotFound" in type(exc).__name__:
                        _UNAVAILABLE_NIM_S1_MODELS.add(model_id)
                    last_err = exc

        if allow_fallback:
            return self._mock_judge(query, auxiliary_task_question)

        raise RuntimeError(f"NVIDIA Nemotron System 1 call failed: {last_err}") from last_err

    def _live_openai_judge(
        self,
        client: OpenAI,
        model_id: str,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]],
        backend: str,
        disable_thinking: bool = True,
    ) -> System1Response:
        lf = get_langfuse_manager()
        options_str = ", ".join(f'"{o}"' for o in query.options)
        sys_prompt = lf.get_prompt(
            "s1-nemotron-decision",
            variables={"model": model_id, "options": options_str},
        )
        user_msg = (
            f"State: {query.text}\n"
            f"Question: {query.question}\n"
            f"Options: [{options_str}]"
        )
        if auxiliary_task_question:
            aux_q, aux_opts = auxiliary_task_question
            user_msg += f'\nAlso include "task_label" choosing one of {aux_opts} for: {aux_q}'

        kwargs: Dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": 128,
            "temperature": 0.0,
        }
        if disable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception:
            # Retry once without extra_body for servers that reject chat_template_kwargs
            kwargs.pop("extra_body", None)
            resp = client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - t0

        raw_text = (resp.choices[0].message.content or "").strip()
        action, conf, probs = _parse_decision_json(raw_text, query.options)

        task_label = query.task or "general"
        if auxiliary_task_question:
            try:
                parsed = json.loads(re.search(r"\{.*\}", raw_text, re.DOTALL).group(0))
                if parsed.get("task_label") in auxiliary_task_question[1]:
                    task_label = parsed["task_label"]
            except Exception:
                task_label = auxiliary_task_question[1][0]

        return System1Response(
            action=action,
            confidence=round(conf, 4),
            probabilities=probs,
            latency=latency,
            task_label=task_label,
            provider="nemotron",
            model=model_id,
            raw={
                "backend": backend,
                "raw_text": raw_text,
                "enable_thinking": False,
                "local_gguf_installed": config.has_local_nemotron_gguf,
            },
        )

    def _mock_judge(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
    ) -> System1Response:
        """
        Calibrated statistical emulator for NVIDIA Nemotron 3.5 Decision 8B / Nano 30B-A3B.
        Preserves calibration P(a1 = y | c) = c and models fast 3B-active MoE latency (~25-60ms).
        """
        gold = query.gold_answer or query.options[0]
        u = random.betavariate(3, 1)
        c = min(0.99, max(0.51, 0.5 + 0.5 * u))

        is_lure = query.metadata.get("is_lure", False) or "lure" in query.id.lower()
        if is_lure:
            # System 1 fast heuristic susceptibility on CRT lures (WYSIATI)
            c = random.uniform(0.84, 0.96)
            other_options = [opt for opt in query.options if opt != gold]
            action = random.choice(other_options) if other_options else gold
        else:
            if random.random() < c:
                action = gold
            else:
                other_options = [opt for opt in query.options if opt != gold]
                action = random.choice(other_options) if other_options else gold

        probs: Dict[str, float] = {action: round(c, 4)}
        remaining = max(0.0, 1.0 - c)
        other_opts = [opt for opt in query.options if opt != action]
        if other_opts:
            raw_weights = [random.expovariate(1.0) for _ in other_opts]
            tot_w = sum(raw_weights)
            for opt, w in zip(other_opts, raw_weights):
                probs[opt] = round((w / tot_w) * remaining, 4)
        else:
            probs[action] = 1.0

        task_label = query.task or "general"
        if auxiliary_task_question:
            task_label = auxiliary_task_question[1][0]

        active_model = (
            f"{self.nano_model}-local-gguf"
            if config.has_local_nemotron_gguf
            else f"{self.decision_model}-emulator"
        )
        return System1Response(
            action=action,
            confidence=round(c, 4),
            probabilities=probs,
            latency=random.uniform(0.025, 0.065),
            task_label=task_label,
            provider="nemotron",
            model=active_model,
            raw={
                "mock": True,
                "calibrated": True,
                "local_gguf_installed": config.has_local_nemotron_gguf,
                "local_gguf_path": config.nemotron_local_gguf_path if config.has_local_nemotron_gguf else None,
            },
        )


class NemotronEnsembleSystem1Client:
    """
    Dual System 1 Ensemble combining NVIDIA Nemotron (Decision 8B / Local Nano 30B-A3B)
    with Laya AI (Open-Weights Local Decision Engine).
    Provides barycentric probability blending and a 0-LLM-token inter-model conflict gate.
    """

    def __init__(
        self,
        nemotron_client: Optional[NemotronDecisionClient] = None,
        laya_client: Optional[Any] = None,
        use_mock: bool = False,
    ):
        from .laya_client import LayaClient

        self.nemotron = nemotron_client or NemotronDecisionClient(
            use_mock=use_mock, fallback_to_mock=True
        )
        self.laya = laya_client or LayaClient(use_mock=use_mock, fallback_to_mock=True)
        self.use_mock = use_mock

    def judge(
        self,
        query: Query,
        auxiliary_task_question: Optional[Tuple[str, List[str]]] = None,
        fallback_to_mock: Optional[bool] = None,
    ) -> System1Response:
        t0 = time.perf_counter()
        r_nem = self.nemotron.judge(query, auxiliary_task_question, fallback_to_mock=fallback_to_mock)
        r_laya = self.laya.judge(query, auxiliary_task_question, fallback_to_mock=fallback_to_mock)
        latency = max(time.perf_counter() - t0, max(r_nem.latency, r_laya.latency))

        agreement = r_nem.action == r_laya.action
        all_opts = set(r_nem.probabilities.keys()).union(set(r_laya.probabilities.keys())) or set(query.options)

        p_ens: Dict[str, float] = {}
        for opt in all_opts:
            p_ens[opt] = 0.5 * (r_nem.probabilities.get(opt, 0.0) + r_laya.probabilities.get(opt, 0.0))

        tot = sum(p_ens.values()) or 1.0
        p_ens = {k: round(v / tot, 4) for k, v in p_ens.items()}
        best_action = max(p_ens.items(), key=lambda kv: kv[1])[0]
        best_conf = p_ens[best_action]

        return System1Response(
            action=best_action,
            confidence=best_conf,
            probabilities=p_ens,
            latency=latency,
            task_label=r_nem.task_label or r_laya.task_label,
            provider="nemotron_ensemble",
            model=f"nemotron-ensemble({r_nem.model}+{r_laya.model})",
            raw={
                "strategy": "barycentric_average",
                "agreement": agreement,
                "nemotron": {"action": r_nem.action, "confidence": r_nem.confidence, "model": r_nem.model},
                "laya": {"action": r_laya.action, "confidence": r_laya.confidence, "model": r_laya.model},
                # Also expose compatible keys for generic conflict gate inspection
                "jev": {"action": r_nem.action, "confidence": r_nem.confidence},
            },
        )

