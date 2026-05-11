"""Animus conversation agent for Home Assistant.

Routes user utterances (text, after STT) through the Animus heartbeat
pipeline and returns the agent's response for TTS playback. Supports
multi-turn conversations via conversation_id tracking.

The conversation agent does NOT control HA entities directly. Entity
control is handled by Animus's own HA plugin (MCP-based), which the
agent uses as a tool during its agentic loop. This integration just
bridges the voice pipeline.
"""

from __future__ import annotations

import logging
from typing import Any

from homeassistant.components import conversation
from homeassistant.components.conversation import ConversationEntity, ConversationResult
from homeassistant.components.conversation.chat_log import ChatLog
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .api import AnimusApiClient, AnimusApiError
from .const import CONF_API_KEY, CONF_URL, DOMAIN

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the Animus conversation entity."""
    client = AnimusApiClient(
        config_entry.data[CONF_URL],
        config_entry.data[CONF_API_KEY],
        async_get_clientsession(hass),
    )
    async_add_entities([AnimusConversationEntity(config_entry, client)])


class AnimusConversationEntity(ConversationEntity):
    """Animus conversation agent.

    Receives transcribed text from the HA voice pipeline, forwards it
    to the Animus backend through the Home Assistant channel adapter,
    and returns the response for TTS synthesis.
    """

    _attr_has_entity_name = True
    _attr_name = None
    _attr_should_poll = False
    _attr_supports_streaming = True

    def __init__(
        self,
        config_entry: ConfigEntry,
        client: AnimusApiClient,
    ) -> None:
        self._config_entry = config_entry
        self._client = client
        self._attr_unique_id = f"{config_entry.entry_id}_conversation"

    @property
    def device_info(self) -> dict[str, Any]:
        return {
            "identifiers": {(DOMAIN, self._config_entry.entry_id)},
            "name": self._config_entry.title,
            "manufacturer": "Animus Labs",
            "model": "Animus",
            "entry_type": "service",
        }

    @property
    def supported_languages(self) -> list[str]:
        return ["en"]

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult:
        """Process a user message through the Animus heartbeat pipeline."""
        try:
            return await self._handle_streaming(user_input, chat_log)
        except Exception:
            _LOGGER.warning(
                "Streaming failed, falling back to non-streaming",
                exc_info=True,
            )
            return await self._handle_non_streaming(user_input, chat_log)

    async def _handle_streaming(
        self,
        user_input: conversation.ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult:
        """Handle message with streaming response."""

        async def _delta_generator():
            yield {"role": "assistant"}
            async for event in self._client.converse_stream(
                text=user_input.text,
                conversation_id=user_input.conversation_id,
                language=user_input.language or "en",
                device_id=getattr(user_input, "device_id", None),
            ):
                event_type = event.get("type")
                if event_type == "token":
                    yield {"content": event["content"]}
                elif event_type == "done":
                    return

        async for _content in chat_log.async_add_delta_content_stream(
            self.entity_id,
            _delta_generator(),
        ):
            pass

        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _handle_non_streaming(
        self,
        user_input: conversation.ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult:
        """Handle message with non-streaming response (fallback)."""
        try:
            result = await self._client.converse(
                text=user_input.text,
                conversation_id=user_input.conversation_id,
                language=user_input.language or "en",
                device_id=getattr(user_input, "device_id", None),
            )
        except AnimusApiError as err:
            _LOGGER.error("Animus conversation failed: %s", err)
            intent_response = intent.IntentResponse(
                language=user_input.language or "en"
            )
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                f"Sorry, I could not reach Animus: {err}",
            )
            return ConversationResult(
                response=intent_response,
                conversation_id=user_input.conversation_id or "",
            )

        response_text = result.get("response", "")
        result_conversation_id = result.get(
            "conversation_id", user_input.conversation_id or ""
        )

        intent_response = intent.IntentResponse(
            language=user_input.language or "en"
        )
        intent_response.async_set_speech(response_text)

        return ConversationResult(
            response=intent_response,
            conversation_id=result_conversation_id,
        )
