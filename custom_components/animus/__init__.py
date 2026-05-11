"""Animus integration for Home Assistant.

Bridges Home Assistant's voice pipeline to an Animus instance,
providing three entity platforms:
  - Conversation agent (text routing through Animus's heartbeat pipeline)
  - Speech-to-text (audio routing to Animus's Parakeet STT engine)
  - Text-to-speech (text routing to Animus's Pocket TTS engine)

The integration also enables Animus to push announcements back to
satellite devices (SAT1, etc.) via assist_satellite services.
"""

from __future__ import annotations

import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .api import AnimusApiClient
from .const import CONF_API_KEY, CONF_URL, DOMAIN, PLATFORMS

_LOGGER = logging.getLogger(__name__)

type AnimusConfigEntry = ConfigEntry


async def async_setup_entry(hass: HomeAssistant, entry: AnimusConfigEntry) -> bool:
    """Set up Animus from a config entry."""
    client = AnimusApiClient(
        entry.data[CONF_URL],
        entry.data[CONF_API_KEY],
        async_get_clientsession(hass),
    )

    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = {
        "client": client,
    }

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    entry.async_on_unload(entry.add_update_listener(_async_options_updated))

    return True


async def async_unload_entry(hass: HomeAssistant, entry: AnimusConfigEntry) -> bool:
    """Unload an Animus config entry."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)

    if unload_ok:
        hass.data[DOMAIN].pop(entry.entry_id, None)
        if not hass.data[DOMAIN]:
            hass.data.pop(DOMAIN, None)

    return unload_ok


async def _async_options_updated(
    hass: HomeAssistant, entry: AnimusConfigEntry
) -> None:
    """Reload the integration when options change."""
    await hass.config_entries.async_reload(entry.entry_id)
