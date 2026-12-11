"""离线转码队列。

针对反馈问题的修复：
1. 断网队列被清空   —— 队列状态持久化到磁盘（原子写），断网时任务保留为 paused，
   恢复联网后继续，绝不丢任务。
2. 执行顺序混乱     —— 严格按入队顺序（FIFO）执行，先入队的先跑。
3. 同一文件重复入队 —— 按文件 key 去重，重复拖入只保留一个任务，不重复转码。
4. 失败任务不重试   —— 失败任务保留在队列中，下一次 process 自动重试，
   最多 max_attempts 次；状态跨重启持久化，不会一直是红的。
5. 取消后从头开始   —— 取消只影响未完成的任务，已完成的保持 done；
   被取消任务保留进度，重新入队后从断点继续。
6. 界面一直"准备中" —— prepare 只做轻量归一化，process 每次都返回每个任务的
   真实状态与进度（pending/running/paused/done/failed/cancelled）。

接口约定（见 README）：
- prepare(items)：可选的批量预处理，返回归一化、去重后的记录列表。
- process(batch, options=None)：处理一批记录，返回与 batch 等长的结果列表。
- reset()：清理跨批状态（内存与磁盘）。

options 支持的键：
- state_path: 状态文件路径，默认 desktop/.queue_state.json
- online: 是否联网，默认 True；False 时任务入队但不执行，状态为 paused
- cancel: 要取消的任务 key/id 列表；已完成的任务不受影响
- max_attempts: 失败最大尝试次数，默认 3
- worker: 实际执行函数 worker(record) 或 worker(record, resume_from=...)，
  缺省时直接标记完成（便于测试/演示）
"""

from __future__ import annotations

import inspect
import json
import os
import threading
import time

_DEFAULT_STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   ".queue_state.json")
_DEFAULT_MAX_ATTEMPTS = 3

# 终态：done 不可被取消/重跑；cancelled 可被重新入队唤醒
_ACTIVE = ("pending", "paused", "running")

_LOCK = threading.RLock()
_STATE = None          # 内存中的队列状态
_STATE_PATH = None     # 当前状态文件路径


# ---------------------------------------------------------------------------
# 状态持久化
# ---------------------------------------------------------------------------

def _empty_state():
    return {"seq": 0, "tasks": {}}


def _load_state(state_path):
    """从磁盘加载队列状态；文件不存在或损坏时返回空队列（不清空内存）。"""
    global _STATE, _STATE_PATH
    with _LOCK:
        if _STATE is not None and _STATE_PATH == state_path:
            return _STATE
        state = _empty_state()
        if os.path.exists(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict) and isinstance(data.get("tasks"), dict):
                    state["tasks"] = data["tasks"]
                    state["seq"] = int(data.get("seq", len(state["tasks"])))
            except (OSError, ValueError):
                # 状态文件损坏：保留空队列，绝不因此丢任务记录之外的异常
                state = _empty_state()
        _STATE = state
        _STATE_PATH = state_path
        return _STATE


def _save_state():
    """原子写状态文件：先写临时文件再替换，断网/断电不会写出半个文件。"""
    with _LOCK:
        if _STATE is None or _STATE_PATH is None:
            return
        tmp_path = _STATE_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(_STATE, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, _STATE_PATH)


# ---------------------------------------------------------------------------
# 记录归一化与去重
# ---------------------------------------------------------------------------

def _normalize(item):
    """把任意形式的输入归一化为 (key, record)。

    key 用于去重：优先取记录里的 key/file/path/name 字段，
    都没有则取整条记录的稳定 JSON。
    """
    if isinstance(item, str):
        record = {"file": item}
    elif isinstance(item, dict):
        record = dict(item)
    else:
        record = {"value": item}
    key = record.get("key") or record.get("file") or record.get("path") \
        or record.get("name")
    if key is None:
        key = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return str(key), record


def _new_task(key, record, seq):
    return {
        "id": "task-%d" % seq,
        "key": key,
        "record": record,
        "status": "pending",
        "attempts": 0,
        "progress": 0.0,
        "order": seq,
        "error": None,
        "result": None,
        "updated_at": time.time(),
    }


def _snapshot(task):
    """返回给调用方/界面的任务快照：永远有真实状态和进度。"""
    return {
        "id": task["id"],
        "key": task["key"],
        "status": task["status"],
        "progress": task["progress"],
        "attempts": task["attempts"],
        "error": task["error"],
        "result": task["result"],
    }


# ---------------------------------------------------------------------------
# 对外接口
# ---------------------------------------------------------------------------

def prepare(items):
    """批量预处理：归一化 + 去重（保留首次出现顺序）。轻量、同步、无副作用。"""
    prepared = []
    seen = set()
    for item in items or []:
        key, record = _normalize(item)
        if key in seen:
            continue
        seen.add(key)
        record["key"] = key
        prepared.append(record)
    return prepared


def _call_worker(worker, record, resume_from):
    """调用执行函数；支持 worker(record) 与 worker(record, resume_from=...) 两种签名。"""
    try:
        params = inspect.signature(worker).parameters
        if "resume_from" in params:
            return worker(record, resume_from=resume_from)
    except (TypeError, ValueError):
        pass
    return worker(record)


def process(batch, options=None):
    """处理一批转码记录，返回与 batch 等长的结果列表。

    行为：
    - 入队时按 key 去重；已完成的任务直接返回原结果，不重复执行。
    - 执行严格按入队顺序（FIFO）。
    - online=False 时不执行、不清队列，任务标记为 paused 并持久化。
    - 失败任务在下一次调用时自动重试，直到达到 max_attempts。
    - cancel 只取消未完成的任务；被取消任务保留进度，重新入队从断点继续。
    """
    options = options or {}
    state_path = options.get("state_path", _DEFAULT_STATE_PATH)
    online = options.get("online", True)
    max_attempts = int(options.get("max_attempts", _DEFAULT_MAX_ATTEMPTS))
    worker = options.get("worker")
    cancel = set(options.get("cancel") or [])

    with _LOCK:
        state = _load_state(state_path)
        tasks = state["tasks"]

        # 1) 取消：只影响未完成任务，保留进度；done 任务不受影响
        for task in tasks.values():
            if task["key"] in cancel or task["id"] in cancel:
                if task["status"] != "done":
                    task["status"] = "cancelled"
                    task["updated_at"] = time.time()

        # 2) 入队（去重）：同 key 已存在则复用；cancelled/failed 被重新唤醒
        #    同一次调用中同时出现在 cancel 里的 key 以取消为准，不唤醒
        batch_keys = []
        for item in batch or []:
            key, record = _normalize(item)
            batch_keys.append(key)
            task = tasks.get(key)
            if task is None:
                state["seq"] += 1
                tasks[key] = _new_task(key, record, state["seq"])
                if key in cancel:
                    tasks[key]["status"] = "cancelled"
            elif task["status"] == "cancelled" and key not in cancel:
                # 重新入队：从断点继续，而不是从头开始
                task["status"] = "pending"
                task["error"] = None
                task["updated_at"] = time.time()
            elif task["status"] == "failed" and task["attempts"] < max_attempts:
                task["status"] = "pending"
                task["updated_at"] = time.time()
            # done / 进行中的任务：保持原样，不重复执行

        # 3) 执行：严格 FIFO；断网则全部置为 paused 等待恢复
        if online:
            pending = sorted(
                (t for t in tasks.values() if t["status"] in ("pending", "paused")),
                key=lambda t: t["order"],
            )
            for task in pending:
                task["status"] = "running"
                task["updated_at"] = time.time()
                try:
                    if worker is not None:
                        task["result"] = _call_worker(
                            worker, task["record"], task["progress"])
                    task["progress"] = 1.0
                    task["status"] = "done"
                    task["error"] = None
                except Exception as exc:  # noqa: BLE001 - 失败要记录并重试
                    task["attempts"] += 1
                    task["error"] = str(exc)
                    if task["attempts"] >= max_attempts:
                        task["status"] = "failed"
                    else:
                        # 留在队列里，下一次 process 自动重试
                        task["status"] = "pending"
                task["updated_at"] = time.time()
                _save_state()  # 每个任务落盘一次，崩溃也不丢进度
        else:
            # 断网：任务保留在队列中，标记 paused，等恢复联网后继续
            for task in tasks.values():
                if task["status"] == "pending":
                    task["status"] = "paused"
                    task["updated_at"] = time.time()

        _save_state()

        # 4) 返回与 batch 等长的结果，界面永远能拿到真实状态
        return [_snapshot(tasks[key]) for key in batch_keys]


def reset():
    """清理跨批状态：内存队列与磁盘状态文件。"""
    global _STATE, _STATE_PATH
    with _LOCK:
        path = _STATE_PATH or _DEFAULT_STATE_PATH
        _STATE = None
        _STATE_PATH = None
        for candidate in {path, _DEFAULT_STATE_PATH}:
            try:
                os.remove(candidate)
            except OSError:
                pass
