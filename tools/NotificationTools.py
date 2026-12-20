"""Narzędzia powiadomień systemowych (Linux notify-send, Windows toast)."""
from __future__ import annotations

import os
from typing import Any

from handlers.ToolHandle import ToolHandle
from tools.PeripheralCommon import (
    PeripheralError,
    failure,
    is_linux,
    is_windows,
    run_cmd,
    run_powershell,
    success,
    which,
)

MAX_TITLE_CHARS = 200
MAX_MESSAGE_CHARS = 2000
MAX_APP_NAME_CHARS = 64
URGENCY_VALUES = ("low", "normal", "critical")

_WINDOWS_TOAST_SCRIPT = r"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.UI.Notifications.ToastNotification, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$texts = $template.GetElementsByTagName("text")
$texts.Item(0).AppendChild($template.CreateTextNode($env:NLP_NOTIFY_TITLE)) | Out-Null
$texts.Item(1).AppendChild($template.CreateTextNode($env:NLP_NOTIFY_MESSAGE)) | Out-Null
$app = $env:NLP_NOTIFY_APP
if ([string]::IsNullOrWhiteSpace($app)) { $app = "NLP Chat" }
$toast = [Windows.UI.Notifications.ToastNotification]::new($template)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show($toast)
"""


def _linux_notify(title: str, message: str, urgency: str, app_name: str) -> str:
    if not which("notify-send"):
        raise PeripheralError(
            "notify-send was not found.",
            hint="Install libnotify-bin (Debian/Ubuntu) or libnotify (Fedora/Arch).",
        )
    result = run_cmd(
        ["notify-send", "-a", app_name, "-u", urgency, "--", title, message],
        timeout=5.0,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PeripheralError(f"notify-send failed: {detail or 'unknown error'}")
    return "notify-send"


def _windows_toast(title: str, message: str, app_name: str) -> str:
    env = os.environ.copy()
    env["NLP_NOTIFY_TITLE"] = title
    env["NLP_NOTIFY_MESSAGE"] = message
    env["NLP_NOTIFY_APP"] = app_name
    run_powershell(_WINDOWS_TOAST_SCRIPT, timeout=10.0, env=env)
    return "powershell_toast"


def send_notification(
    title: str,
    message: str = "",
    urgency: str = "normal",
    app_name: str = "NLP Chat",
) -> dict[str, Any]:
    """Wyświetla powiadomienie systemowe."""
    if not isinstance(title, str) or not title.strip():
        return failure("Notification title is required.")
    if len(title) > MAX_TITLE_CHARS:
        return failure(
            f"Notification title exceeds {MAX_TITLE_CHARS} characters.",
            hint="Shorten the title and try again.",
        )
    if message is None:
        message = ""
    if not isinstance(message, str):
        return failure("Notification message must be a string.")
    if len(message) > MAX_MESSAGE_CHARS:
        return failure(
            f"Notification message exceeds {MAX_MESSAGE_CHARS} characters.",
            hint="Shorten the message and try again.",
        )
    urgency = str(urgency or "normal").strip().lower()
    if urgency not in URGENCY_VALUES:
        return failure(
            f"Unsupported notification urgency '{urgency}'.",
            hint="Use one of: low, normal, critical.",
        )
    app_name = str(app_name or "NLP Chat").strip() or "NLP Chat"
    if len(app_name) > MAX_APP_NAME_CHARS:
        return failure(
            f"Notification app name exceeds {MAX_APP_NAME_CHARS} characters."
        )

    try:
        if is_linux():
            backend = _linux_notify(title, message, urgency, app_name)
        elif is_windows():
            backend = _windows_toast(title, message, app_name)
        else:
            return failure(
                "System notifications are not supported on this platform.",
                hint="Supported platforms are Windows and Linux.",
            )
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not show the notification: {error}")

    return success(backend=backend, urgency=urgency, app_name=app_name)


NOTIFICATION_TOOL_DEFINITIONS = [
    {
        "name": "send_notification",
        "description": "Shows a desktop notification.",
        "properties": {
            "title": {
                "type": "string",
                "description": "Notification title (max 200 characters).",
            },
            "message": {
                "type": "string",
                "description": "Notification body (max 2000 characters).",
            },
            "urgency": {
                "type": "string",
                "enum": list(URGENCY_VALUES),
                "description": "Notification urgency on Linux.",
            },
            "app_name": {
                "type": "string",
                "description": "Application name shown with the notification.",
            },
        },
        "required": ["title"],
        "risk": ("write",),
        "policy": "allow",
    },
]

AVAILABLE_NOTIFICATION_TOOLS = {
    "send_notification": send_notification,
}


def register_tools(tool_handle: ToolHandle) -> None:
    """Rejestruje narzędzia powiadomień systemowych."""
    for definition in NOTIFICATION_TOOL_DEFINITIONS:
        tool_handle.create_tool(**definition)
    for name, function in AVAILABLE_NOTIFICATION_TOOLS.items():
        tool_handle.register_function(name, function)
