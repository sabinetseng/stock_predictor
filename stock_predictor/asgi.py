"""
ASGI entrypoint for Django Channels.
支援 HTTP + WebSocket。
"""
import os
from django.core.asgi import get_asgi_application
from channels.routing import ProtocolTypeRouter, URLRouter
from channels.auth import AuthMiddlewareStack
from channels.security.websocket import AllowedHostsOriginValidator

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "stock_predictor.settings")

# 確保 apps 載入
import apps.stocks.routing

django_asgi_app = get_asgi_application()

application = ProtocolTypeRouter({
    "http": get_asgi_application(),
    "websocket": AllowedHostsOriginValidator(
        AuthMiddlewareStack(
            URLRouter(apps.stocks.routing.websocket_urlpatterns)
        )
    ),
}