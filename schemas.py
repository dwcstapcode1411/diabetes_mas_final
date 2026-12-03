"""Chuẩn hóa giao thức thông điệp liên lạc giữa các tác tử trong Hệ Đa Tác Tử (Project v2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PROTOCOL_VERSION: str = "2.0"

AGENT_MESSAGE_FIELDS: tuple[str, ...] = (
    "request_id",
    "agent",
    "status",
    "payload",
    "evidence",
    "version",
)


@dataclass
class AgentMessage:
    """Thông điệp chuẩn hóa gồm đúng 6 trường phục vụ giao tiếp giữa 7 tác tử."""

    request_id: str
    agent: str
    status: str
    payload: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    version: str = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("AgentMessage.request_id phải là chuỗi không rỗng.")
        if not isinstance(self.agent, str) or not self.agent.strip():
            raise ValueError("AgentMessage.agent phải là chuỗi không rỗng.")
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("AgentMessage.status phải là chuỗi không rỗng.")
        if not isinstance(self.payload, dict):
            raise TypeError("AgentMessage.payload phải là dict.")
        if not isinstance(self.evidence, list):
            raise TypeError("AgentMessage.evidence phải là list.")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("AgentMessage.version phải là chuỗi không rỗng.")

    def to_dict(self) -> dict[str, Any]:
        """Xuất từ điển gồm đúng 6 trường chuẩn hóa JSON-serializable."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentMessage":
        """Khởi tạo AgentMessage từ dict và kiểm tra đủ 6 trường bắt buộc."""
        missing = [key for key in AGENT_MESSAGE_FIELDS if key not in data]
        if missing:
            raise ValueError(f"Thiếu trường bắt buộc trong AgentMessage: {missing}")
        return cls(
            request_id=data["request_id"],
            agent=data["agent"],
            status=data["status"],
            payload=data["payload"],
            evidence=data["evidence"],
            version=data["version"],
        )
