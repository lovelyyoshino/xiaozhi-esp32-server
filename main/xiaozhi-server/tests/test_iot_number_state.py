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
