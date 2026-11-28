"""Langfuse 추적 (11주차 수업 방식, SDK 5.2.0). 로컬 서버에만 보낸다.

- LANGFUSE_BASE_URL 이 localhost/127.0.0.1 이 아니면 켜지 않는다. 리뷰 본문이 PC 밖으로 나가지 않게 한다.
- 키가 없거나 서버가 응답하지 않으면 끄고 계속한다(fail-open). 분류 결과와 로컬 trace.jsonl 은 그대로 남는다.
- Langfuse 자체 오류가 분류를 멈추게 하지 않는다. 오류는 self.error 에 남기고 매니페스트에 적는다.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from urllib.parse import urlparse

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def read_env(path) -> dict:
    """.env 의 KEY=VALUE 를 읽는다 (값은 출력하지 않는다)."""
    out = {}
    try:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return out


class Tracer:
    def __init__(self, env: dict | None = None, environment: str = "dev", release: str = "",
                 enabled: bool = True):
        self.enabled, self.error, self.lf, self.base_url = False, None, None, None
        if not enabled:
            self.error = "disabled_by_flag"
            return
        env = {**os.environ, **(env or {})}
        base = env.get("LANGFUSE_BASE_URL") or env.get("LANGFUSE_HOST") or ""
        pk, sk = env.get("LANGFUSE_PUBLIC_KEY"), env.get("LANGFUSE_SECRET_KEY")
        if not (base and pk and sk):
            self.error = "langfuse_env_missing"
            return
        if urlparse(base).hostname not in LOCAL_HOSTS:
            self.error = "langfuse_not_localhost"  # 로컬이 아니면 보내지 않는다
            return
        try:
            import httpx
            from langfuse import Langfuse
            self.lf = Langfuse(base_url=base, public_key=pk, secret_key=sk, environment=environment,
                               release=release, sample_rate=1.0,
                               httpx_client=httpx.Client(timeout=15, trust_env=False))
            if not self.lf.auth_check():
                self.error = "langfuse_auth_failed"
                return
        except Exception as e:  # noqa: BLE001 - 추적 실패는 분류를 멈추지 않는다
            self.error = f"langfuse_init: {type(e).__name__}: {e}"[:300]
            return
        self.enabled, self.base_url = True, base

    def _fail(self, e: Exception) -> None:
        self.error = f"langfuse_runtime: {type(e).__name__}: {e}"[:300]
        self.enabled = False

    @contextmanager
    def observe(self, propagate: dict | None = None, **kw):
        """start_as_current_observation 을 감싼다. 꺼져 있으면 None 을 넘긴다."""
        if not self.enabled:
            yield None
            return
        cms = []
        try:
            cm = self.lf.start_as_current_observation(**kw)
            obs = cm.__enter__()
            cms.append(cm)
            if propagate:
                from langfuse import propagate_attributes
                pm = propagate_attributes(**propagate)
                pm.__enter__()
                cms.append(pm)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            for c in reversed(cms):
                try:
                    c.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass
            yield None
            return
        exc = (None, None, None)
        try:
            yield obs
        except BaseException:
            exc = sys.exc_info()
            raise
        finally:
            for c in reversed(cms):
                try:
                    c.__exit__(*exc)
                except Exception as e:  # noqa: BLE001
                    self._fail(e)

    def update(self, obs, **kw) -> None:
        if obs is None or not self.enabled:
            return
        try:
            obs.update(**kw)
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def score(self, trace_id, name: str, value, data_type: str, comment: str | None = None) -> None:
        if not (self.enabled and trace_id):
            return
        try:
            self.lf.create_score(trace_id=trace_id, name=name, value=value, data_type=data_type,
                                 comment=comment)
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def trace_url(self, trace_id) -> str | None:
        if not (self.enabled and trace_id):
            return None
        try:
            return self.lf.get_trace_url(trace_id=trace_id)
        except Exception:  # noqa: BLE001
            return None

    def flush(self) -> None:
        if self.lf is None:
            return
        try:
            self.lf.flush()
        except Exception as e:  # noqa: BLE001
            self._fail(e)
