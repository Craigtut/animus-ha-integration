"""Animus text-to-speech entity for Home Assistant.

Routes text from the HA voice pipeline to Animus's Pocket TTS engine
for speech synthesis. Supports voice selection (Animus's 8 built-in
voices plus custom uploaded voices with zero-shot cloning).

Implements both batch and streaming TTS:
  - async_get_tts_audio: batch mode (full text in, full audio out)
  - async_stream_tts_audio: streaming mode (text chunks in, audio chunks out)

When the conversation entity streams tokens, HA's pipeline feeds text
chunks to async_stream_tts_audio. This buffers tokens until sentence
boundaries, then streams each sentence through Animus's chunked TTS
endpoint. The satellite starts playing audio while later sentences
are still being generated.
"""

from __future__ import annotations

import io
import logging
import re
import struct
import wave
from collections.abc import AsyncGenerator
from typing import Any

from homeassistant.components.tts import (
    TextToSpeechEntity,
    TTSAudioRequest,
    TTSAudioResponse,
    TtsAudioType,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .api import AnimusApiClient, AnimusApiError
from .const import (
    CONF_API_KEY,
    CONF_URL,
    DOMAIN,
)

_LOGGER = logging.getLogger(__name__)

SENTENCE_END_RE = re.compile(r"[.!?]\s")
SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2  # 16-bit Int16LE
NUM_CHANNELS = 1


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the Animus TTS entity."""
    client = AnimusApiClient(
        config_entry.data[CONF_URL],
        config_entry.data[CONF_API_KEY],
        async_get_clientsession(hass),
    )
    async_add_entities([AnimusTTSEntity(config_entry, client)])


def _wav_header(sample_rate: int, channels: int, sample_width: int) -> bytes:
    """Build a WAV header with streaming data size (0x7FFFFFFF).

    Using a large placeholder size lets players start decoding before
    the stream ends. The actual PCM data follows this header.
    """
    data_size = 0x7FFFFFFF
    byte_rate = sample_rate * channels * sample_width
    block_align = channels * sample_width

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,          # file size - 8
        b"WAVE",
        b"fmt ",
        16,                       # fmt chunk size
        1,                        # PCM format
        channels,
        sample_rate,
        byte_rate,
        block_align,
        sample_width * 8,         # bits per sample
        b"data",
        data_size,
    )
    return header


def _pcm_to_wav(pcm_data: bytes, sample_rate: int, channels: int, sample_width: int) -> bytes:
    """Wrap raw PCM data in a WAV container with correct size."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


class AnimusTTSEntity(TextToSpeechEntity):
    """Animus text-to-speech provider.

    Sends text to Animus's Pocket TTS engine and returns WAV audio.
    Voice can be configured in integration options.
    """

    _attr_has_entity_name = True
    _attr_name = "TTS"
    _attr_should_poll = False

    def __init__(
        self,
        config_entry: ConfigEntry,
        client: AnimusApiClient,
    ) -> None:
        self._config_entry = config_entry
        self._client = client
        self._attr_unique_id = f"{config_entry.entry_id}_tts"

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
    def default_language(self) -> str:
        return "en"

    async def async_supports_streaming_input(self) -> bool:
        """Signal that this TTS entity can handle streamed text input."""
        return True

    async def async_get_tts_audio(
        self,
        message: str,
        language: str,
        options: dict[str, Any] | None = None,
    ) -> TtsAudioType:
        """Generate speech audio from Animus's Pocket TTS engine (batch)."""
        try:
            audio_bytes = await self._client.synthesize(text=message)
        except AnimusApiError as err:
            _LOGGER.error("Animus TTS failed: %s", err)
            return (None, None)

        if not audio_bytes:
            _LOGGER.error("Animus TTS returned empty audio")
            return (None, None)

        return ("wav", audio_bytes)

    async def async_stream_tts_audio(
        self, request: TTSAudioRequest
    ) -> TTSAudioResponse:
        """Stream TTS audio: receive text chunks, yield audio chunks.

        Buffers incoming text tokens until sentence boundaries, then
        sends each complete sentence to Animus's streaming TTS endpoint.
        Audio chunks are yielded as WAV data as they arrive.

        The first yield is a WAV header with streaming size. Subsequent
        yields are raw Int16LE PCM data from each sentence, forming a
        single continuous WAV stream.
        """
        return TTSAudioResponse(
            extension="wav",
            data_gen=self._stream_audio(request.message_gen),
        )

    async def _stream_audio(
        self, message_gen: AsyncGenerator[str, None]
    ) -> AsyncGenerator[bytes, None]:
        """Accumulate text into sentences and stream TTS per-sentence."""
        buffer = ""
        header_sent = False

        async for token in message_gen:
            buffer += token

            while True:
                match = SENTENCE_END_RE.search(buffer)
                if not match:
                    break

                sentence_end = match.end()
                sentence = buffer[:sentence_end].strip()
                buffer = buffer[sentence_end:]

                if sentence:
                    if not header_sent:
                        yield _wav_header(SAMPLE_RATE, NUM_CHANNELS, SAMPLE_WIDTH)
                        header_sent = True

                    async for pcm_chunk in self._synthesize_sentence(sentence):
                        yield pcm_chunk

        # Flush remaining text
        remaining = buffer.strip()
        if remaining:
            if not header_sent:
                yield _wav_header(SAMPLE_RATE, NUM_CHANNELS, SAMPLE_WIDTH)

            async for pcm_chunk in self._synthesize_sentence(remaining):
                yield pcm_chunk

    async def _synthesize_sentence(
        self, text: str
    ) -> AsyncGenerator[bytes, None]:
        """Stream raw PCM chunks for a single sentence."""
        try:
            async for chunk in self._client.synthesize_stream(text=text):
                yield chunk
        except AnimusApiError as err:
            _LOGGER.error("Streaming TTS failed for sentence: %s", err)
