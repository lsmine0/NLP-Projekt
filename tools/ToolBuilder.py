from pathlib import Path
from typing import Iterable

from handlers.ToolHandle import ToolHandle


def build_tools(
    *,
    files: bool = True,
    math: bool = True,
    web: bool = True,
    code: bool = True,
    images: bool = True,
    interactions: bool = True,
    meta: bool = True,
    peripherals: bool = True,
    workspace_dir=None,
    allowed_dirs: Iterable[str | Path] | None = None,
    policy_overrides: dict[str, str] | None = None,
    risk_policies: dict[str, str] | None = None,
    protected_paths: Iterable[str | Path] | None = None,
    outside_read_policy: str = "deny",
) -> ToolHandle:
    """Zbuduj rejestr z wybranymi grupami narzędzi.

    ``workspace_dir`` is the primary directory used for relative paths and
    writes. File writes are validated against ``workspace_dir`` plus optional
    ``allowed_dirs``; reads may use absolute paths outside those roots and are
    governed by ``outside_read_policy`` (``allow`` / ``ask`` / ``deny``).

    ``meta`` registers ``list_tools``, the introspection tool that lets the agent
    discover its own registry (names, short descriptions and - on request - full
    parameter details). It is infrastructure rather than a feature group, so it
    stays on by default even when every other group is disabled.

    ``peripherals`` registers brightness, screenshot, system volume and printing
    tools. Optional dependencies are imported lazily inside the tools, so a
    missing package never prevents the registry from being built.
    """

    roots: list[str | Path] = []
    if workspace_dir is not None:
        roots.append(workspace_dir)
    if allowed_dirs is not None:
        roots.extend(allowed_dirs)
    # Bez jawnego workspace/allowed_dirs biblioteka zachowuje dotychczasowe
    # działanie (brak konfinacji). Aplikacja zawsze przekazuje workspace.
    allowed_directories = roots or None
    primary_root = workspace_dir or (roots[0] if roots else None)

    tool_handle = ToolHandle(
        allowed_directories=allowed_directories,
        primary_root=primary_root,
        policy_overrides=policy_overrides,
        risk_policies=risk_policies,
        protected_paths=protected_paths,
        outside_read_policy=outside_read_policy,
    )

    # Rejestr narzędzi = single source of truth; list_tools musi być zarejestrowany
    # przed pozosta grupami, żeby był pierwszy w schemie i w logach.
    if meta:
        from tools.MetaTools import register_meta_tools

        register_meta_tools(tool_handle)
    if files:
        from tools.FileTools import register_tools

        register_tools(tool_handle)
    if images:
        # #51: inspekcja załączników po ID (zakres sesji - handlers.ToolHandle).
        # #70: crop_image / resize_image (ryzyko "write" -> polityka zgód #53).
        from tools.ImageTools import register_tools as register_image_tools

        register_image_tools(tool_handle)
    if math:
        from tools.MathTools import register_math_tools

        register_math_tools(tool_handle)
    if web:
        from tools.WebSearchTools import register_web_search_tools

        register_web_search_tools(tool_handle)
    if code:
        from tools.CodeTools import register_code_tools

        register_code_tools(
            tool_handle,
            workspace_dir=workspace_dir or (roots[0] if roots else None),
            allowed_directories=roots,
        )
    if interactions:
        from tools.InteractionTools import register_interaction_tools

        register_interaction_tools(tool_handle)
    if peripherals:
        # Jasność, screenshot, głośność, powiadomienia, schowek, media, sesja
        # i druk (Windows/Linux). Zależności opcjonalne są importowane leniwie.
        from tools.AudioTools import register_tools as register_audio_tools
        from tools.ClipboardTools import register_tools as register_clipboard_tools
        from tools.DisplayTools import register_tools as register_display_tools
        from tools.MediaTools import register_tools as register_media_tools
        from tools.NotificationTools import register_tools as register_notification_tools
        from tools.PeripheralCommon import register_capabilities_tool
        from tools.PrintTools import register_tools as register_print_tools
        from tools.SystemTools import register_tools as register_system_tools

        register_capabilities_tool(tool_handle)
        register_display_tools(tool_handle)
        register_audio_tools(tool_handle)
        register_notification_tools(tool_handle)
        register_clipboard_tools(tool_handle)
        register_media_tools(tool_handle)
        register_system_tools(tool_handle)
        register_print_tools(tool_handle)
    return tool_handle
