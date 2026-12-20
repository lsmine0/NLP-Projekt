"""GitHub REST adapter. Repository and credentials are controlled by the host."""
import os
import re

import requests

from integrations.base import ApplicationResult, Operation


class GitHubAdapter:
    def __init__(self, application_id, config, *, environ=None, transport=None):
        if set(config) - {'repository', 'token_env', 'timeout_s', 'allow_create'}:
            raise ValueError('Nieznana opcja adaptera GitHub (sekrety podawaj przez token_env).')
        repository = config.get('repository', '')
        if not isinstance(repository, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
            raise ValueError('repository musi mieć format właściciel/repozytorium.')
        if any(p in {'.', '..'} for p in repository.split('/')):
            raise ValueError('Nieprawidłowe repository.')
        timeout = config.get('timeout_s', 5)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 8:
            raise ValueError('timeout_s musi być w zakresie (0, 8].')
        token_env = config.get('token_env', 'NLP_GITHUB_TOKEN')
        if not isinstance(token_env, str) or not re.fullmatch(r'[A-Z_][A-Z0-9_]*', token_env):
            raise ValueError('token_env musi być nazwą zmiennej środowiskowej.')
        if not isinstance(config.get('allow_create', False), bool):
            raise ValueError('allow_create musi być wartością logiczną.')
        self.id = application_id
        self.repository = repository
        self.timeout = timeout
        self.allow_create = config.get('allow_create', False)
        self._token = (os.environ if environ is None else environ).get(token_env, '')
        # No session/thread/network is created on construction. Each call owns its response.
        self._transport = transport or requests.request

    def operations(self):
        operations = [Operation('read_issue', f'GitHub {self.repository}: odczytaj zadanie.', {
            'type': 'object', 'properties': {'number': {'type': 'integer', 'minimum': 1}},
            'required': ['number'], 'additionalProperties': False,
        })]
        if self.allow_create:
            operations.append(Operation('create_issue',
                f'GitHub {self.repository}: OPUBLIKUJ nowe zadanie z podanym tytułem i opisem.', {
                    'type': 'object', 'properties': {
                        'title': {'type': 'string', 'minLength': 1, 'maxLength': 150},
                        'body': {'type': 'string', 'maxLength': 250},
                    }, 'required': ['title', 'body'], 'additionalProperties': False,
                }, changes_state=True))
        return tuple(operations)

    def _request(self, method, suffix='', payload=None):
        headers = {'Accept': 'application/vnd.github+json',
                   'X-GitHub-Api-Version': '2022-11-28',
                   'User-Agent': 'NLP-Projekt-application-adapter'}
        if self._token:
            headers['Authorization'] = f'Bearer {self._token}'
        response = None
        try:
            response = self._transport(method, f'https://api.github.com/repos/{self.repository}{suffix}',
                                       headers=headers, json=payload, timeout=self.timeout,
                                       allow_redirects=False)
            if response.status_code in (401, 403):
                return ApplicationResult.failure('github_access_denied_or_rate_limited')
            if response.status_code == 404:
                return ApplicationResult.failure('github_not_found_or_no_access')
            expected = 201 if method == 'POST' else 200
            if response.status_code != expected:
                return ApplicationResult.failure('github_write_outcome_unknown_do_not_retry' if method == 'POST'
                                                 else 'github_http_error')
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError('Invalid JSON object')
            return ApplicationResult(True, data)
        except (requests.Timeout, requests.ConnectionError):
            return ApplicationResult.failure('github_write_outcome_unknown_do_not_retry' if method == 'POST'
                                             else 'github_connection_or_timeout')
        except (requests.RequestException, ValueError, TypeError):
            return ApplicationResult.failure('github_write_outcome_unknown_do_not_retry' if method == 'POST'
                                             else 'github_invalid_response')
        finally:
            if response is not None:
                response.close()

    def check_connection(self):
        result = self._request('GET')
        if not result.success:
            return result
        return ApplicationResult(True, {'repository': self.repository, 'connected': True})

    def execute(self, operation, arguments, *, chat_id=None):
        # Also validate direct adapter use, outside ToolHandle.
        from integrations.registry import validate_arguments
        selected = next((op for op in self.operations() if op.name == operation), None)
        if selected is None:
            return ApplicationResult.failure('unknown_operation')
        try:
            validate_arguments(selected.parameters, arguments)
        except ValueError:
            return ApplicationResult.failure('invalid_arguments')
        if operation == 'create_issue':
            if not self._token:
                return ApplicationResult.failure('github_missing_credentials')
            result = self._request('POST', '/issues', arguments)
        else:
            result = self._request('GET', f'/issues/{arguments["number"]}')
        if not result.success:
            return result
        data = result.result
        if not isinstance(data.get('number'), int) or not isinstance(data.get('title'), str):
            return ApplicationResult.failure('github_write_outcome_unknown_do_not_retry' if selected.changes_state
                                             else 'github_invalid_response')
        if self._token:
            data = dict(data)
            for field in ('title', 'body'):
                if isinstance(data.get(field), str):
                    data[field] = data[field].replace(self._token, '***')
        # Minimize external content and never copy headers, credentials or arbitrary response fields.
        return ApplicationResult(True, {'number': data['number'], 'title': data['title'][:150],
                                        'state': data.get('state'),
                                        'url': f'https://github.com/{self.repository}/issues/{data["number"]}',
                                        'body': str(data.get('body') or '')[:400]})

    def close(self):
        self._token = ''
