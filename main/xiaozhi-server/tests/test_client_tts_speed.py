"""客户端按连接调语速：hello / tts_config 消息、火山双流 TTS 的 speech_rate 换算和状态回报。

@author pony
@date 2026-11-24
@version v1.0.0
@last_modified 2026-11-24
@changelog
    - v1.0.0 (2026-11-24): 新增
"""

import asyncio
import importlib
import json
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.fixture
def mods(monkeypatch):
    logger = Mock()
    logger.bind.return_value = logger
    if "config.logger" not in sys.modules or not hasattr(sys.modules["config.logger"], "setup_logging"):
        stub = ModuleType("config.logger")
        stub.setup_logging = lambda: logger
        monkeypatch.setitem(sys.modules, "config.logger", stub)
    else:  # 真模块在导入时会去拉智控台配置；只要 setup_logging 就够了
        monkeypatch.setattr(sys.modules["config.logger"], "setup_logging", lambda: logger)
    names = ("core.utils.tts_speed", "core.providers.tts.base", "core.providers.tts.huoshan_double_stream",
             "core.handle.helloHandle", "core.handle.textMessageHandlerRegistry")
    return SimpleNamespace(**{name.rsplit(".", 1)[1]: importlib.import_module(name) for name in names})


CONFIG = {
    "type": "huoshan_double_stream", "appid": "app", "access_token": "token", "resource_id": "volc.service_type.10029",
    "speaker": "zh_female_wanwanxiaohe_moon_bigtts", "ws_url": "wss://example.invalid/tts", "authorization": "Bearer;",
    "audio_params": {"speech_rate": 80, "loudness_rate": 0},
}


def provider(mods, client_speed=None, config=CONFIG):
    tts = mods.huoshan_double_stream.TTSProvider(dict(config), delete_audio_file=True)
    tts.conn = SimpleNamespace(client_tts_speed=client_speed)
    return tts


def sent_audio_params(tts):
    return json.loads(tts.get_payload_bytes(event=100, speaker=tts.voice))["req_params"]["audio_params"]


def make_conn(tts=None, client_speed=None):
    logger = Mock()
    logger.bind.return_value = logger
    return SimpleNamespace(
        tts=tts, client_tts_speed=client_speed, session_id="s1", stop_event=threading.Event(), logger=logger,
        welcome_msg={"type": "hello", "audio_params": {"sample_rate": 24000}}, websocket=AsyncMock(),
    )


def sent_json(conn):
    return [json.loads(call.args[0]) for call in conn.websocket.send.await_args_list]


async def drain():
    for _ in range(5):
        await asyncio.sleep(0)


def test_client_speed_is_clamped_and_validated(mods):
    parse = mods.tts_speed.parse_client_speed
    assert parse(None) is None
    assert parse(1.4) == 1.4 and parse("1.25") == 1.25 and parse(1) == 1.0
    assert parse(3) == 2.0 and parse(0.2) == 0.5
    for bad in (True, "abc", 0, -1, float("nan"), float("inf"), [1]):
        with pytest.raises(ValueError):
            parse(bad)


def test_without_client_speed_payload_is_unchanged(mods):
    tts = provider(mods)
    assert sent_audio_params(tts) == {"speech_rate": 80, "loudness_rate": 0, "format": "pcm"}
    tts.conn = None  # TTS 刚建好、还没打开音频通道
    assert sent_audio_params(tts)["speech_rate"] == 80


@pytest.mark.parametrize("speed, rate", [(1.0, 0), (2.0, 100), (0.5, -50), (1.25, 25), (1.15, 15), (1.4, 40)])
def test_client_speed_maps_to_speech_rate(mods, speed, rate):
    tts = provider(mods, speed)
    assert sent_audio_params(tts) == {"speech_rate": rate, "loudness_rate": 0, "format": "pcm"}
    assert tts.audio_params == {"speech_rate": 80, "loudness_rate": 0}  # 不改实例上的配置


def test_speed_status(mods):
    tts = provider(mods)
    assert tts.speed_status(None) == {"supported": True, "speed": 1.8, "default": 1.8}
    assert tts.speed_status(1.2) == {"supported": True, "speed": 1.2, "default": 1.8}
    plain = provider(mods, config={**CONFIG, "audio_params": {"speech_rate": "bad"}})
    assert plain.speed_status(None) == {"supported": True, "speed": 1.0, "default": 1.0}
    unsupported = mods.base.TTSProviderBase.speed_status(object(), 1.2)
    assert unsupported == {"supported": False, "speed": None, "default": None}


def test_hello_with_tts_sets_speed_and_reports(mods):
    conn = make_conn(provider(mods))

    async def scenario():
        await mods.helloHandle.handleHelloMessage(conn, {"type": "hello", "tts": {"speed": 1.4}})
        await drain()

    asyncio.run(scenario())
    assert conn.client_tts_speed == 1.4
    welcome, status = sent_json(conn)
    assert welcome["type"] == "hello"
    assert status == {"type": "tts_config", "session_id": "s1", "supported": True, "speed": 1.4, "default": 1.8}


def test_hello_without_tts_sends_nothing_extra(mods):
    conn = make_conn(provider(mods))

    async def scenario():
        await mods.helloHandle.handleHelloMessage(conn, {"type": "hello"})
        await drain()

    asyncio.run(scenario())
    assert conn.client_tts_speed is None
    assert [m["type"] for m in sent_json(conn)] == ["hello"]


def test_tts_config_message_sets_resets_and_ignores_bad_values(mods):
    handler = mods.textMessageHandlerRegistry.TextMessageHandlerRegistry().get_handler("tts_config")
    conn = make_conn(provider(mods), client_speed=1.4)

    async def send(message):
        await handler.handle(conn, message)
        await drain()
        return sent_json(conn)[-1]

    async def scenario():
        assert (await send({"type": "tts_config", "speed": 1.6}))["speed"] == 1.6
        assert conn.client_tts_speed == 1.6
        bad = await send({"type": "tts_config", "speed": "fast"})
        assert conn.client_tts_speed == 1.6 and bad["speed"] == 1.6  # 坏值不改，照常回报
        query = await send({"type": "tts_config"})
        assert conn.client_tts_speed == 1.6 and query["speed"] == 1.6
        reset = await send({"type": "tts_config", "speed": None})
        assert conn.client_tts_speed is None and reset["speed"] == reset["default"] == 1.8

    asyncio.run(scenario())


def test_status_waits_for_tts_and_gives_up_when_connection_closes(mods):
    conn = make_conn(tts=None)
    tts = provider(mods)

    async def scenario():
        task = asyncio.create_task(mods.tts_speed.send_tts_speed_status(conn, wait_s=2))
        await asyncio.sleep(0.25)
        assert not conn.websocket.send.await_args_list  # TTS 还没建好
        conn.tts = tts
        await asyncio.wait_for(task, 1)
        assert sent_json(conn)[-1]["default"] == 1.8

        closed = make_conn(tts=None)
        closed.stop_event.set()
        await asyncio.wait_for(mods.tts_speed.send_tts_speed_status(closed, wait_s=2), 0.5)
        assert not closed.websocket.send.await_args_list

        broken = make_conn(tts)
        broken.websocket.send.side_effect = ConnectionError("closed")
        await mods.tts_speed.send_tts_speed_status(broken)  # 连接断了不抛异常

    asyncio.run(scenario())
