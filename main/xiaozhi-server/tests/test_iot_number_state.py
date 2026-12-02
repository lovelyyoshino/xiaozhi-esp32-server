"""设备上报的 IoT 状态：number 属性 int / float 互通。

服务端把 number 属性初始化成 0（int），设备常报 1.35 这类小数（语速、最大速度）。
原来按 type() 严格比较，小数永远存不进来，查询工具一直答「0」。

@author pony
@date 2026-12-02
@version v1.0.0
@last_modified 2026-12-02
@changelog
    - v1.0.0 (2026-12-02): 新增
"""

import asyncio
import importlib
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def iot(monkeypatch):
    logger = Mock()
    logger.bind.return_value = logger
    if "config.logger" not in sys.modules or not hasattr(sys.modules["config.logger"], "setup_logging"):
        stub = ModuleType("config.logger")
        stub.setup_logging = lambda: logger
        monkeypatch.setitem(sys.modules, "config.logger", stub)
    else:  # 真模块在导入时会去拉智控台配置；只要 setup_logging 就够了
        monkeypatch.setattr(sys.modules["config.logger"], "setup_logging", lambda: logger)
    handler = importlib.import_module("core.providers.tools.device_iot.iot_handler")
    monkeypatch.setattr(handler, "logger", logger)
    return handler


def device(iot, prop_type):
    descriptor = iot.IotDescriptor("SpeechRate", "语速", {"speed": {"description": "倍速", "type": prop_type}}, {})
    return SimpleNamespace(iot_descriptors={"SpeechRate": descriptor})


def report(iot, conn, value):
    asyncio.run(iot.handleIotStatus(conn, [{"name": "SpeechRate", "state": {"speed": value}}]))
    return conn.iot_descriptors["SpeechRate"].properties[0]["value"]


@pytest.mark.parametrize("value", [1.35, -1.0, 2, 0.5])
def test_number_property_accepts_int_and_float(iot, value):
    conn = device(iot, "number")
    assert report(iot, conn, value) == value


def test_number_property_keeps_following_updates(iot):
    conn = device(iot, "number")
    report(iot, conn, 1.35)
    assert report(iot, conn, 1) == 1  # 先存了小数，再报整数也照收


@pytest.mark.parametrize("value", [True, "1.35", None])
def test_number_property_still_rejects_other_types(iot, value):
    conn = device(iot, "number")
    assert report(iot, conn, value) == 0


def test_boolean_property_rejects_numbers(iot):
    conn = device(iot, "boolean")
    assert report(iot, conn, 1) is False
    assert report(iot, conn, True) is True


def test_states_before_descriptors_wait_for_them(iot):
    """连接时描述符和完整状态一起到；描述符要等组件初始化完才登记，状态先处理就会对不上设备被丢掉。"""
    registered = device(iot, "number").iot_descriptors
    conn = SimpleNamespace(iot_descriptors={}, stop_event=threading.Event())

    async def scenario():
        status = asyncio.create_task(iot.handleIotStatus(conn, [{"name": "SpeechRate", "state": {"speed": 1.4}}]))
        await asyncio.sleep(0.3)
        conn.iot_descriptors.update(registered)  # handleIotDescriptors 稍后才登记
        await asyncio.wait_for(status, 2)

    asyncio.run(scenario())
    assert registered["SpeechRate"].properties[0]["value"] == 1.4


@pytest.mark.parametrize("closed", [False, True])
def test_states_give_up_without_descriptors(iot, monkeypatch, closed):
    monkeypatch.setattr(iot, "STATUS_WAIT_S", 0.3)
    conn = SimpleNamespace(iot_descriptors={}, stop_event=threading.Event())
    if closed:
        conn.stop_event.set()
    started = time.monotonic()
    asyncio.run(iot.handleIotStatus(conn, [{"name": "SpeechRate", "state": {"speed": 1.4}}]))
    assert time.monotonic() - started < (0.1 if closed else 1.0)
    assert conn.iot_descriptors == {}
