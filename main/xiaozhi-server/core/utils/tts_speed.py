"""客户端语速：设备在 hello（"tts": {"speed": 1.4}）或 tts_config 消息里给出倍速，只影响这一个连接的语音合成。

不给或给 null 时用智控台里 TTS 的配置；服务端每次收到后回一条 tts_config，告诉设备实际语速和默认语速。

@author pony
@date 2026-11-24
@version v1.0.0
@last_modified 2026-11-24
@changelog
    - v1.0.0 (2026-11-24): 按连接覆盖语速，回报实际语速和默认语速
"""

import asyncio
import json
import math

TAG = __name__

MIN_SPEED = 0.5
MAX_SPEED = 2.0
STATUS_WAIT_S = 10.0  # hello 到达时这个连接的 TTS 可能还没建好，最多等这么久再回报

_status_tasks = set()  # 持有回报任务的引用，避免任务还没跑完就被回收


def parse_client_speed(value):
    """客户端给的倍速 → 截到 [MIN_SPEED, MAX_SPEED]；None 表示跟随服务端配置。不是正数时抛 ValueError。"""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"语速不是数字: {value!r}")
    try:
        speed = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"语速不是数字: {value!r}") from None
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError(f"语速必须是正数: {value!r}")
    return round(min(MAX_SPEED, max(MIN_SPEED, speed)), 2)


def apply_client_tts(conn, params):
    """按客户端消息更新本连接的语速，并安排回报。params 里没有 speed 时只回报当前状态。"""
    if "speed" in params:
        try:
            conn.client_tts_speed = parse_client_speed(params["speed"])
        except ValueError as e:
            conn.logger.bind(tag=TAG).warning(f"忽略客户端语速: {e}")
        else:
            shown = conn.client_tts_speed if conn.client_tts_speed is not None else "跟随服务端配置"
            conn.logger.bind(tag=TAG).info(f"客户端语速: {shown}")
    task = asyncio.create_task(send_tts_speed_status(conn))
    _status_tasks.add(task)
    task.add_done_callback(_status_tasks.discard)


async def send_tts_speed_status(conn, wait_s=STATUS_WAIT_S):
    """等这个连接的 TTS 建好，回报 {"supported", "speed", "default"}（倍速）。"""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_s
    while conn.tts is None:
        if conn.stop_event.is_set() or loop.time() >= deadline:
            return
        await asyncio.sleep(0.1)
    status = conn.tts.speed_status(conn.client_tts_speed)
    message = {"type": "tts_config", "session_id": conn.session_id, **status}
    try:
        await conn.websocket.send(json.dumps(message))
    except Exception as e:  # 连接已断开：下次连接的 hello 会再带上语速
        conn.logger.bind(tag=TAG).debug(f"回报语速失败: {e}")
