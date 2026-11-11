"""Environment-only service authentication and transport settings."""

import ipaddress
import os
from pathlib import Path


def service_token():
    token = os.environ.get("INFERGRID_TOKEN", "")
    if not token and os.environ.get("INFERGRID_TOKEN_FILE"):
        token = Path(os.environ["INFERGRID_TOKEN_FILE"]).read_text().strip()
    if ("INFERGRID_TOKEN" in os.environ or "INFERGRID_TOKEN_FILE" in os.environ) and len(
        token
    ) < 32:
        raise ValueError("configured service token must contain at least 32 characters")
    return token


def loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_bind(host):
    if not loopback(host):
        if len(service_token()) < 32:
            raise ValueError("network binds require INFERGRID_TOKEN of at least 32 characters")
        if not os.getenv("INFERGRID_TLS_CERT") and os.getenv("INFERGRID_ALLOW_INSECURE") != "1":
            raise ValueError("network binds require TLS or explicit private-network insecure mode")


def channel(target):
    import grpc

    options = [
        ("grpc.max_send_message_length", 2_000_000),
        ("grpc.max_receive_message_length", 2_000_000),
    ]
    ca = os.getenv("INFERGRID_TLS_CA")
    if ca:
        credentials = grpc.ssl_channel_credentials(Path(ca).read_bytes())
        return grpc.aio.secure_channel(target, credentials, options=options)
    host = target.rsplit(":", 1)[0].strip("[]")
    if not loopback(host) and (os.getenv("INFERGRID_ALLOW_INSECURE") != "1" or not service_token()):
        raise ValueError("remote gRPC requires TLS or authenticated private transport")
    return grpc.aio.insecure_channel(target, options=options)


def metadata():
    token = service_token()
    return (("authorization", f"Bearer {token}"),) if token else ()
