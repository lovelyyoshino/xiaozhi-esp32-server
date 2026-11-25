"""客户端调整本连接的语速：{"type": "tts_config", "speed": 1.4}，speed 为 null 表示恢复服务端配置。

@author pony
@date 2026-11-24
@version v1.0.0
@last_modified 2026-11-24
@changelog
    - v1.0.0 (2026-11-24): 新增
"""

from typing import Any, Dict

from core.handle.textMessageHandler import TextMessageHandler
from core.handle.textMessageType import TextMessageType
from core.utils.tts_speed import apply_client_tts


class TtsConfigMessageHandler(TextMessageHandler):
    """客户端语速消息处理器"""

    @property
    def message_type(self) -> TextMessageType:
        return TextMessageType.TTS_CONFIG

    async def handle(self, conn, msg_json: Dict[str, Any]) -> None:
        apply_client_tts(conn, msg_json)
