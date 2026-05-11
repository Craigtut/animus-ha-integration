"""Constants for the Animus integration."""

DOMAIN = "animus"

CONF_URL = "url"
CONF_API_KEY = "api_key"
CONF_PAIRING_CODE = "pairing_code"
CONF_VOICE_ID = "voice_id"
CONF_STT_ENABLED = "stt_enabled"
CONF_TTS_ENABLED = "tts_enabled"
CONF_SATELLITE_ENTITY = "satellite_entity"

DEFAULT_PORT = 3000
DEFAULT_VOICE_ID = "alba"

ATTR_CONVERSATION_ID = "conversation_id"

PLATFORMS = ["conversation", "stt", "tts"]
