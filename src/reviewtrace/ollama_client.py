"""로컬 Ollama 호출 (9·10단계). 공급자 오류와 계약 실패를 다른 코드로 돌려준다 (13·14주차)."""
from __future__ import annotations

import json
import time

import requests


class ProviderError(Exception):
    """모델 서버 쪽 문제. code: provider_unavailable / provider_timeout / provider_http_<status>"""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


class OllamaClient:
    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout: float = 180,
                 options: dict | None = None, session=None):
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.options = options or {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 384}
        self.http = session or requests.Session()
        self.http.trust_env = False  # 로컬 주소만 부른다
        self.info = None

    def _post(self, route: str, payload: dict) -> dict:
        try:
            r = self.http.post(self.base_url + route, json=payload, timeout=(5, self.timeout))
        except requests.Timeout as e:
            raise ProviderError("provider_timeout", str(e)) from e
        except requests.ConnectionError as e:
            raise ProviderError("provider_unavailable", str(e)) from e
        if r.status_code != 200:
            raise ProviderError(f"provider_http_{r.status_code}", r.text[:200])
        return r.json()

    def probe(self) -> dict:
        try:
            version = self.http.get(self.base_url + "/api/version", timeout=5).json()["version"]
        except requests.RequestException as e:
            raise ProviderError("provider_unavailable", str(e)) from e
        show = self._post("/api/show", {"model": self.model})
        tags = self.http.get(self.base_url + "/api/tags", timeout=5).json().get("models", [])
        digest = next((m.get("digest") for m in tags if m.get("name") == self.model or m.get("model") == self.model), None)
        self.info = {"ollama_version": version, "model": self.model, "digest": digest,
                     "capabilities": show.get("capabilities", []),
                     "quantization": (show.get("details") or {}).get("quantization_level"),
                     "parameter_size": (show.get("details") or {}).get("parameter_size")}
        return self.info

    def chat(self, messages: list[dict], schema: dict) -> dict:
        if self.info is None:
            self.probe()
        payload = {"model": self.model, "messages": messages, "stream": False, "format": schema,
                   "keep_alive": "30m", "options": self.options}
        if "thinking" in self.info["capabilities"]:
            payload["think"] = False
        start = time.perf_counter()
        resp = self._post("/api/chat", payload)
        latency = (time.perf_counter() - start) * 1000
        return {"raw": (resp.get("message") or {}).get("content", ""),
                "done_reason": resp.get("done_reason"),
                "latency_ms": round(latency, 1),
                "load_ms": round(resp.get("load_duration", 0) / 1e6, 1),
                "input_tokens": resp.get("prompt_eval_count"),
                "output_tokens": resp.get("eval_count"),
                "options": dict(self.options)}


def parse_json(raw: str):
    try:
        return json.loads(raw), None
    except (ValueError, TypeError) as e:
        return None, f"json_syntax: {e}"
