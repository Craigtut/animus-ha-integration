"""Animus speech-to-text entity for Home Assistant.

Routes audio from the HA voice pipeline to Animus's Parakeet TDT v3
STT engine for transcription. Audio arrives as a stream of PCM chunks
from the ESPHome device (via HA's pipeline), gets collected into a
WAV buffer, and sent to Animus's REST endpoint.
"""

from __future__ import annotations

import io
import logging
import struct
import wave
from collections.abc import AsyncIterable
from typing import Any

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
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
    """Set up the Animus STT entity if enabled."""
    client = AnimusApiClient(
        config_entry.data[CONF_URL],
        config_entry.data[CONF_API_KEY],
        async_get_clientsession(hass),
    )
    async_add_entities([AnimusSTTEntity(config_entry, client)])


class AnimusSTTEntity(SpeechToTextEntity):
    """Animus speech-to-text provider.

    Receives audio from the HA voice pipeline, wraps it in a WAV
    container, and sends it to Animus's Parakeet STT endpoint.
    """

    _attr_has_entity_name = True
    _attr_name = "STT"
    _attr_should_poll = False

    def __init__(
        self,
        config_entry: ConfigEntry,
        client: AnimusApiClient,
    ) -> None:
        self._config_entry = config_entry
        self._client = client
        self._attr_unique_id = f"{config_entry.entry_id}_stt"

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

    @property
    def supported_formats(self) -> list[AudioFormats]:
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        return [AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self,
        metadata: SpeechMetadata,
        stream: AsyncIterable[bytes],
    ) -> SpeechResult:
        """Collect audio chunks and send to Animus for transcription."""
        pcm_data = bytearray()
        async for chunk in stream:
            pcm_data += chunk

        if not pcm_data:
            return SpeechResult(text="", result=SpeechResultState.ERROR)

        wav_data = _pcm_to_wav(
            bytes(pcm_data),
            sample_rate=16000,
            channels=1,
            bit_depth=16,
        )

        try:
            text = await self._client.transcribe(
                audio_data=wav_data,
                sample_rate=16000,
                channels=1,
                bit_depth=16,
                language=metadata.language,
            )
        except AnimusApiError as err:
            _LOGGER.error("Animus STT failed: %s", err)
            return SpeechResult(text="", result=SpeechResultState.ERROR)

        if not text:
            return SpeechResult(text="", result=SpeechResultState.ERROR)

        _LOGGER.debug("Animus STT result: %s", text)
        return SpeechResult(text=text, result=SpeechResultState.SUCCESS)


def _pcm_to_wav(
    pcm_data: bytes,
    sample_rate: int,
    channels: int,
    bit_depth: int,
) -> bytes:
    """Wrap raw PCM data in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(bit_depth // 8)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()
