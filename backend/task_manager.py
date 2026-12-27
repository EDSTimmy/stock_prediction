"""线程安全的后台任务队列与 SSE 事件流管理器。"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable


@dataclass
class TaskState:
    task_id: str
    kind: str  # "fetch" | "train"
    status: str = "pending"  # "pending" | "running" | "completed" | "failed" | "cancelled"
    created_at: str = field(default_factory=lambda: dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    started_at: float = field(default_factory=time.time)
    progress: float = 0.0
    current_label: str = "等待启动..."
    events: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def push_event(self, evt: dict[str, Any]) -> None:
        with self.lock:
            payload = dict(evt)
            payload.setdefault("ts", dt.datetime.now().strftime("%H:%M:%S"))
            self.events.append(payload)
            if payload.get("message"):
                self.logs.append(f"[{payload['ts']}] {payload['message']}")
                self.current_label = str(payload["message"])
                if len(self.logs) > 500:
                    self.logs = self.logs[-500:]

            if payload.get("type") == "progress":
                tot = max(1, int(payload.get("total", 1)))
                cur = int(payload.get("current", 0))
                self.progress = round(min(1.0, cur / tot), 4)
            elif payload.get("type") == "epoch":
                ep = int(payload.get("epoch", 0))
                tot = max(1, int(payload.get("total_epochs", 1)))
                self.progress = round(min(0.99, ep / tot), 4)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "task_id": self.task_id,
                "kind": self.kind,
                "status": self.status,
                "created_at": self.created_at,
                "elapsed_sec": round(time.time() - self.started_at, 1),
                "progress": self.progress,
                "current_label": self.current_label,
                "logs": list(self.logs[-120:]),
                "result": self.result,
                "error": self.error,
            }


class TaskManager:
    """管理数据抓取与模型训练后台线程任务，支持多客户端订阅 SSE 流。"""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskState] = {}
        self._lock = threading.Lock()

    def create_and_start(
        self,
        kind: str,
        worker: Callable[[Callable[[dict[str, Any]], None], threading.Event], Any],
    ) -> TaskState:
        task_id = f"{kind}_{uuid.uuid4().hex[:10]}"
        state = TaskState(task_id=task_id, kind=kind, status="running", started_at=time.time())
        with self._lock:
            self._tasks[task_id] = state
            # 只保留最近 40 个任务记录，防止内存膨胀
            if len(self._tasks) > 40:
                oldest = list(self._tasks.keys())[0]
                del self._tasks[oldest]

        def _runner() -> None:
            try:
                res = worker(state.push_event, state.cancel_event)
                with state.lock:
                    state.result = res
                    if state.cancel_event.is_set():
                        state.status = "cancelled"
                    else:
                        state.status = "completed"
                        state.progress = 1.0
                state.push_event(
                    {
                        "type": "done",
                        "status": state.status,
                        "progress": state.progress,
                        "message": "任务已完成" if state.status == "completed" else "任务已取消",
                        "result": res,
                    }
                )
            except InterruptedError as exc:
                with state.lock:
                    state.status = "cancelled"
                    state.error = str(exc)
                state.push_event({"type": "done", "status": "cancelled", "message": str(exc)})
            except Exception as exc:
                with state.lock:
                    state.status = "failed"
                    state.error = str(exc)
                state.push_event(
                    {
                        "type": "done",
                        "status": "failed",
                        "error": str(exc),
                        "message": f"任务失败: {exc}",
                    }
                )

        t = threading.Thread(target=_runner, name=f"quant-{task_id}", daemon=True)
        t.start()
        return state

    def get(self, task_id: str) -> TaskState | None:
        with self._lock:
            return self._tasks.get(task_id)

    def cancel(self, task_id: str) -> bool:
        task = self.get(task_id)
        if task is None:
            return False
        task.cancel_event.set()
        task.push_event({"type": "log", "level": "warning", "message": "已收到取消请求，正在安全停止..."})
        return True

    def get_active(self, kind: str) -> TaskState | None:
        with self._lock:
            for t in reversed(list(self._tasks.values())):
                if t.kind == kind and t.status in ("pending", "running"):
                    return t
        return None

    async def stream_events(self, task_id: str) -> AsyncGenerator[str, None]:
        """按 SSE 协议实时输出指定任务的全部事件直到终态。"""
        task = self.get(task_id)
        if task is None:
            yield f"data: {json.dumps({'type': 'done', 'status': 'failed', 'error': '任务不存在'}, ensure_ascii=False)}\n\n"
            return

        cursor = 0
        while True:
            with task.lock:
                batch = task.events[cursor:]
                cursor = len(task.events)
                status = task.status

            for evt in batch:
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"

            if status in ("completed", "failed", "cancelled") and cursor >= len(task.events):
                break
            await asyncio.sleep(0.25)


task_manager = TaskManager()
