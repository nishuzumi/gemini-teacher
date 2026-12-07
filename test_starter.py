import json
import unittest
from unittest.mock import patch


class StartupSocket:
    def __init__(self, response='{"setupComplete":{}}'):
        self.response = response
        self.sent = []

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def recv(self):
        return self.response

    async def __aiter__(self):
        yield '{"serverContent":{"outputTranscription":{"text":"OK"},"turnComplete":true}}'


class StartupTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}),
            patch("dotenv.load_dotenv"),
            patch("pyaudio.PyAudio"),
        ):
            from starter import AudioLoop

        cls.AudioLoop = AudioLoop

    async def test_starts_voice_coaching_with_a_single_setup_message(self):
        socket = StartupSocket()
        coach = self.AudioLoop()
        coach.ws = socket
        await coach.startup()

        self.assertEqual(len(socket.sent), 1)
        setup = socket.sent[0]["setup"]
        self.assertEqual(setup["generationConfig"], {"responseModalities": ["AUDIO"]})
        instruction = setup["systemInstruction"]["parts"][0]["text"]
        self.assertIn("Speak your entire response out loud", instruction)
        self.assertIn("brief explanation in Chinese", instruction)

    async def test_rejects_a_response_that_does_not_confirm_setup(self):
        coach = self.AudioLoop()
        coach.ws = StartupSocket('{"serverContent":{}}')

        with self.assertRaisesRegex(RuntimeError, "did not acknowledge session setup"):
            await coach.startup()
