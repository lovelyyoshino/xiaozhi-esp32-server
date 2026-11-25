from enum import Enum


class TextMessageType(Enum):
    """消息类型枚举"""
    HELLO = "hello"
    ABORT = "abort"
    LISTEN = "listen"
    IOT = "iot"
    MCP = "mcp"
    SERVER = "server"
    PING = "ping"
    DIRECT_TTS = "direct_tts"  # 直接TTS播报，不经过LLM
    TTS_CONFIG = "tts_config"  # 客户端调整本连接的语速
