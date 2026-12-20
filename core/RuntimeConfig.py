"""Runtime-only configuration. Credentials never pass through SettingsStore."""
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class RuntimeConfig:
    endpoint: str = 'http://127.0.0.1:11434/v1'
    model: str = ''
    api_key: str = field(default='ollam', repr=False)
    request_timeout: float = 300.0
    workspace: Path = field(default_factory=Path.cwd)
    allowed_directories: tuple[Path, ...] = ()
    data_dir: Path = field(default_factory=lambda: Path('data'))
    provider_name: str = 'ollama'
    approval_timeout: float = 300.0
    max_response_tokens: int = 0
    response_timeout: float = 300.0
    stream_idle_timeout: float = 30.0
    tool_timeout: float = 10.0
    outside_read_policy: str = 'ask'
    applications_config: Path | None = None
    mcp_config: Path | None = None

    def __post_init__(self):
        parsed = urlsplit(self.endpoint)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError('Endpoint musi być adresem HTTP(S) bez danych logowania, query i fragmentu.')
        if not math.isfinite(self.request_timeout) or self.request_timeout <= 0:
            raise ValueError('Timeout musi być dodatnią, skończoną liczbą.')
        if not math.isfinite(self.approval_timeout) or self.approval_timeout <= 0:
            raise ValueError('Timeout zatwierdzeń musi być dodatnią, skończoną liczbą.')
        if (isinstance(self.max_response_tokens, bool)
                or not isinstance(self.max_response_tokens, int)
                or not 0 <= self.max_response_tokens <= 131072):
            raise ValueError('Limit tokenów odpowiedzi musi być liczbą 0..131072.')
        for name, value in (
            ('response_timeout', self.response_timeout),
            ('stream_idle_timeout', self.stream_idle_timeout),
            ('tool_timeout', self.tool_timeout),
        ):
            if not math.isfinite(value) or value <= 0 or value > 86400:
                raise ValueError(f'{name} musi być dodatnią, skończoną liczbą (maks. 86400 s).')
        policy = str(self.outside_read_policy or '').strip().lower()
        if policy not in ('allow', 'ask', 'deny'):
            raise ValueError('Polityka odczytu poza workspace musi być allow, ask lub deny.')
        object.__setattr__(self, 'outside_read_policy', policy)
        if self.provider_name not in ('ollama', 'local', 'openai'):
            raise ValueError('Nieobsługiwany provider.')
        if self.provider_name == 'openai' and self.api_key == 'ollam':
            raise ValueError('Brak klucza API (OPENAI_API_KEY).')
        workspace = Path(self.workspace).expanduser().resolve()
        object.__setattr__(self, 'workspace', workspace)
        directories: list[Path] = [workspace]
        for raw in self.allowed_directories or ():
            path = Path(raw).expanduser()
            try:
                resolved = path.resolve(strict=False)
            except OSError as exc:
                raise ValueError(f'Nieprawidłowy dozwolony katalog: {path}') from exc
            if path.exists() and not resolved.is_dir():
                raise ValueError(f'Dozwolona ścieżka nie jest katalogiem: {path}')
            if resolved not in directories:
                directories.append(resolved)
        object.__setattr__(self, 'allowed_directories', tuple(directories))
        object.__setattr__(self, 'data_dir', Path(self.data_dir).expanduser().resolve())

    @staticmethod
    def _setting(env, cfg, env_name, setting_name, default):
        """Env ma pierwszeństwo przed settings.json; puste env nie nadpisuje."""
        raw = env.get(env_name)
        if raw is None or raw == '':
            raw = cfg.get(setting_name, default)
        return raw

    @staticmethod
    def _path_items(raw) -> tuple[Path, ...]:
        if raw is None or raw == '':
            return ()
        items = raw.split(os.pathsep) if isinstance(raw, str) else raw
        return tuple(
            Path(str(item).strip())
            for item in items
            if str(item).strip()
        )

    @classmethod
    def from_env(cls, settings=None, *, provider_name=None, environ=None):
        env = os.environ if environ is None else environ
        cfg = settings or {}
        allowed_raw = env.get('NLP_ALLOWED_DIRS')
        if allowed_raw is None or allowed_raw == '':
            allowed_raw = cfg.get('allowed_directories', ())
        return cls(
            endpoint=env.get('NLP_ENDPOINT') or cfg.get('ollama_endpoint') or env.get('OLLAMA_ENDPOINT') or cls.endpoint,
            model=env.get('NLP_MODEL') or cfg.get('ollama_model') or env.get('OLLAMA_MODEL', ''),
            api_key=env.get('OPENAI_API_KEY') or env.get('OLLAMA_API_KEY') or 'ollam',
            request_timeout=float(env.get('NLP_REQUEST_TIMEOUT', '300')),
            workspace=Path(env.get('NLP_WORKSPACE') or Path.cwd()),
            allowed_directories=cls._path_items(allowed_raw),
            data_dir=Path(env.get('CHAT_DATA_DIR') or Path(__file__).resolve().parents[1] / 'data'),
            provider_name=provider_name or env.get('NLP_PROVIDER', 'ollama'),
            approval_timeout=float(env.get('NLP_APPROVAL_TIMEOUT', '300')),
            max_response_tokens=int(cls._setting(
                env, cfg, 'NLP_MAX_RESPONSE_TOKENS', 'max_response_tokens', 0
            )),
            response_timeout=float(cls._setting(
                env, cfg, 'NLP_RESPONSE_TIMEOUT', 'response_timeout', 300
            )),
            stream_idle_timeout=float(cls._setting(
                env, cfg, 'NLP_STREAM_IDLE_TIMEOUT', 'stream_idle_timeout', 30
            )),
            tool_timeout=float(cls._setting(
                env, cfg, 'NLP_TOOL_TIMEOUT', 'tool_timeout', 10
            )),
            applications_config=Path(env['NLP_APPLICATIONS_CONFIG']).expanduser().resolve() if env.get('NLP_APPLICATIONS_CONFIG') else None,
            mcp_config=Path(env['NLP_MCP_CONFIG']).expanduser().resolve() if env.get('NLP_MCP_CONFIG') else None,
            outside_read_policy=str(cls._setting(
                env, cfg, 'NLP_OUTSIDE_READ_POLICY', 'outside_read_policy', 'ask'
            )),
        )
