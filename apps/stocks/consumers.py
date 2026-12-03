import json
import logging
from channels.generic.websocket import AsyncWebsocketConsumer

logger = logging.getLogger(__name__)

class TrainingConsumer(AsyncWebsocketConsumer):
    """
    WebSocket Consumer for real-time training progress.
    """

    async def connect(self):
        self.stock_code = self.scope["url_route"]["kwargs"]["stock_code"]
        self.group_name = f"training_{self.stock_code}"

        await self.channel_layer.group_add(self.group_name, self.channel_name)
        await self.accept()

        await self.send(text_data=json.dumps({
            "type": "connected",
            "stock_code": self.stock_code,
            "message": f"Connected to training updates for {self.stock_code}"
        }))
        logger.info(f"WebSocket connected: {self.stock_code}")

    async def disconnect(self, close_code):
        await self.channel_layer.group_discard(self.group_name, self.channel_name)
        logger.info(f"WebSocket disconnected: {self.stock_code} (code: {close_code})")

    async def receive(self, text_data):
        try:
            data = json.loads(text_data)
            msg_type = data.get("type")

            if msg_type == "ping":
                await self.send(text_data=json.dumps({"type": "pong"}))
            elif msg_type == "subscribe":
                pass
        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON received: {text_data}")

    async def training_progress(self, event):
        await self.send(text_data=json.dumps({
            "type": "progress",
            **event["data"]
        }))

    async def training_complete(self, event):
        await self.send(text_data=json.dumps({
            "type": "complete",
            **event["data"]
        }))

    async def training_error(self, event):
        await self.send(text_data=json.dumps({
            "type": "error",
            **event["data"]
        }))