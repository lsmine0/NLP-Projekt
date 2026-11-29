"""Explicit, configuration-driven application registration in the existing ToolHandle."""
import json
from copy import deepcopy
import re
from pathlib import Path

from handlers.ToolHandle import current_tool_session
from integrations.base import ApplicationResult, Operation

_NAME = re.compile(r'[a-z][a-z0-9]{0,19}')


def validate_arguments(schema, arguments):
    """Supported contract: flat object, string/integer/boolean, required, bounds, enum.

    Unsupported schemas fail at registration; adapters needing nested schemas
    should extend this validator and its tests explicitly or use the existing MCP path.
    """
    if not isinstance(arguments, dict) or set(arguments) - set(schema['properties']):
        raise ValueError('invalid_arguments')
    if set(schema.get('required', ())) - set(arguments):
        raise ValueError('missing_arguments')
    for name, value in arguments.items():
        prop = schema['properties'][name]
        kind = prop['type']
        valid = ((kind == 'string' and isinstance(value, str)) or
                 (kind == 'integer' and type(value) is int) or
                 (kind == 'boolean' and type(value) is bool))
        if not valid or ('enum' in prop and value not in prop['enum']):
            raise ValueError('invalid_argument_type')
        if kind == 'string' and not prop.get('minLength', 0) <= len(value) <= prop.get('maxLength', 100000):
            raise ValueError('invalid_argument_length')
        if kind == 'integer' and not prop.get('minimum', float('-inf')) <= value <= prop.get('maximum', float('inf')):
            raise ValueError('invalid_argument_range')


def _validate_operation(operation):
    schema = operation.parameters
    if not isinstance(operation.name, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,29}', operation.name):
        raise ValueError('Nieprawidłowa nazwa operacji.')
    if (schema.get('type') != 'object' or schema.get('additionalProperties') is not False
            or not isinstance(schema.get('properties'), dict)
            or set(schema) - {'type', 'properties', 'required', 'additionalProperties'}):
        raise ValueError('Adapter wymaga jawnego, płaskiego schematu parametrów.')
    if set(schema.get('required', ())) - set(schema['properties']):
        raise ValueError('Nieprawidłowe wymagane parametry.')
    for name, prop in schema['properties'].items():
        if not isinstance(name, str) or not isinstance(prop, dict):
            raise ValueError('Nieprawidłowy parametr.')
        if prop.get('type') not in {'string', 'integer', 'boolean'} or set(prop) - {
                'type', 'description', 'enum', 'minLength', 'maxLength', 'minimum', 'maximum'}:
            raise ValueError('Nieobsługiwany schemat parametru.')


class ApplicationRegistry:
    def __init__(self, tools):
        self.tools = tools
        self._adapters = {}
        self._names = []
        self._closed = False

    def add(self, adapter):
        if self._closed or not _NAME.fullmatch(adapter.id) or adapter.id in self._adapters:
            raise ValueError('Nieprawidłowy lub powtórzony identyfikator aplikacji.')
        operations = (*deepcopy(adapter.operations()), Operation('connection',
            f'{adapter.id}: sprawdź połączenie z aplikacją.',
            {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}))
        names = [f'app_{adapter.id}_{op.name}' for op in operations]
        if len(set(names)) != len(names) or any(self.tools.get_tool(n) for n in names):
            raise ValueError('Kolizja nazw narzędzi aplikacji.')
        for op in operations:
            _validate_operation(op)
        registered = []
        try:
            for op, name in zip(operations, names):
                self.tools.create_tool_from_schema(
                    name, op.description, op.parameters,
                    function=self._executor(adapter, op), source='application', server=adapter.id,
                    risk=('external', 'write') if op.changes_state else ('external', 'read'),
                    kind='application_action' if op.changes_state else 'tool',
                    # Keep writes at least ask even if a broad risk policy says allow.
                    policy='ask' if op.changes_state else None,
                )
                registered.append(name)
        except Exception:
            for name in registered:
                self.tools.delete_tool(name)
            raise
        self._adapters[adapter.id] = adapter
        self._names.extend(names)

    def _executor(self, adapter, operation):
        def execute(**arguments):
            try:
                validate_arguments(operation.parameters, arguments)
            except ValueError:
                return {'success': False, 'error': 'application_invalid_arguments'}
            scope = current_tool_session() or {}
            try:
                result = (adapter.check_connection() if operation.name == 'connection' else
                          adapter.execute(operation.name, dict(arguments), chat_id=scope.get('chat_id')))
                if not isinstance(result, ApplicationResult) or type(result.success) is not bool:
                    return {'success': False, 'error': 'application_invalid_result'}
                if not result.success:
                    code = result.error if isinstance(result.error, str) and re.fullmatch(r'[a-z][a-z0-9_]{0,79}', result.error) else 'application_failed'
                    return {'success': False, 'error': code}
                return {'success': True, 'application': adapter.id,
                        'operation': operation.name, 'data': result.result}
            except TimeoutError:
                return {'success': False, 'error': 'application_outcome_unknown_do_not_retry' if operation.changes_state
                        else 'application_timeout'}
            except Exception:
                return {'success': False, 'error': 'application_outcome_unknown_do_not_retry' if operation.changes_state
                        else 'application_failed'}
        execute.validate_arguments = lambda arguments: validate_arguments(operation.parameters, arguments)
        return execute

    def close(self):
        if self._closed:
            return
        self._closed = True
        for name in self._names:
            self.tools.delete_tool(name)
        for adapter in self._adapters.values():
            try:
                adapter.close()
            except Exception:
                pass
        self._adapters.clear()
        self._names.clear()


def build_applications(tools, config_path=None, *, factories=None):
    """Only explicitly supplied config is loaded; factories are trusted host code.

    No dynamic import from config or tool arguments. Credentials belong to adapters,
    never the model, SettingsStore or tool schemas. MCP apps retain mcp_servers.json.
    """
    registry = ApplicationRegistry(tools)
    if config_path is None:
        return registry
    from integrations.github import GitHubAdapter
    factories = {'github': GitHubAdapter} if factories is None else factories
    try:
        raw = json.loads(Path(config_path).expanduser().read_text(encoding='utf-8'))
        if not isinstance(raw, dict) or set(raw) != {'applications'} or not isinstance(raw['applications'], dict):
            raise ValueError('Nieprawidłowy plik konfiguracji integracji.')
        for application_id, entry in raw['applications'].items():
            if not isinstance(entry, dict) or set(entry) - {'adapter', 'enabled', 'config'}:
                raise ValueError('Nieprawidłowa konfiguracja aplikacji.')
            if type(entry.get('enabled', True)) is not bool:
                raise ValueError('enabled musi być wartością logiczną.')
            if not entry.get('enabled', True):
                continue
            factory = factories.get(entry.get('adapter'))
            if factory is None or not isinstance(entry.get('config', {}), dict):
                raise ValueError('Nieznany adapter aplikacji.')
            adapter = factory(application_id, entry.get('config', {}))
            try:
                registry.add(adapter)
            except Exception:
                adapter.close()
                raise
        return registry
    except Exception:
        registry.close()
        raise ValueError('Nie udało się wczytać konfiguracji aplikacji; sprawdź instrukcję.') from None
