from abc import ABC, abstractmethod

from langchain_core.chat_history import BaseChatMessageHistory


class BaseMemoryBackend(ABC):
    """Contrato que debe cumplir cualquier backend de memoria"""

    @abstractmethod
    def get_history(self, session_id: str) -> BaseChatMessageHistory:
        """Retorna el historial de mensajes para una sesion"""

    @abstractmethod
    def clear_history(self, session_id: str) -> None:
        """Elimina el historial de una sesion"""

    @abstractmethod
    def list_sessions(self) -> list[str]:
        """Lista todos los sessions_ids disponibles"""
