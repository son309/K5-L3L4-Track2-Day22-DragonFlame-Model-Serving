"""Windows binary discovery and child cleanup, without a model or native process."""
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace

import pytest

from servekit import server


def test_find_uses_exe_in_configured_directory(tmp_path, monkeypatch):
    binary = tmp_path / 'llama-server.exe'
    binary.touch()
    monkeypatch.setenv('LLAMA_BIN_DIR', str(tmp_path))
    monkeypatch.setattr(server, 'os', SimpleNamespace(name='nt', environ=server.os.environ))
    assert Path(server.find('llama-server')) == binary


def test_windows_server_terminates_and_waits_on_exception(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(server, 'find', lambda _: 'llama-server.exe')
    monkeypatch.setattr(server, 'healthy', Mock(side_effect=[False, True]))
    monkeypatch.setattr(server.subprocess, 'Popen', Mock(return_value=process))
    monkeypatch.setattr(server, 'os', SimpleNamespace(name='nt', environ=server.os.environ))
    with pytest.raises(RuntimeError, match='measurement failed'):
        with server.llama_server('model.gguf', log=tmp_path / 'server.log'):
            raise RuntimeError('measurement failed')
    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=20)
    process.send_signal.assert_not_called()


def test_threads_are_optional_and_validated(monkeypatch):
    monkeypatch.delenv('LLAMA_THREADS', raising=False)
    assert server.resource_flags() == []
    monkeypatch.setenv('LLAMA_THREADS', '4')
    assert server.resource_flags() == ['-t', '4']
    monkeypatch.setenv('LLAMA_THREADS', '0')
    with pytest.raises(ValueError, match='positive integer'):
        server.resource_flags()
