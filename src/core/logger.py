"""自研统一日志包装器（替换 ok.Logger）。"""
from __future__ import annotations

import logging
import sys

_FORMATTER = logging.Formatter(
    fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)


class Logger:
    """提供统一的 Logger 获取方法。"""

    @staticmethod
    def get_logger(name: str = "skibo") -> logging.Logger:
        logger = logging.getLogger(name)
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(_FORMATTER)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger


def configure_session_log(data_root):
    """独占分配新会话文件；追加处理器允许logging重配置关闭后安全重开。"""
    from pathlib import Path
    import time
    import uuid

    directory = Path(data_root) / 'logs'
    directory.mkdir(parents=True, exist_ok=True)
    for _ in range(32):
        path = directory / ('desktop-' + time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex + '.log')
        try:
            # 独占只用于首次分配，不能留在FileHandler.mode里：dictConfig会close处理器。
            with path.open('x', encoding='utf-8'):
                pass
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError('无法分配新的会话日志文件，未覆盖已有日志')
    handler = logging.FileHandler(path, mode='a', encoding='utf-8')
    handler.setFormatter(_FORMATTER)
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    return handler, path


def session_logging_smoke():
    """在临时目录重现Uvicorn重配置并检查重开；不启动服务或游戏。"""
    from tempfile import TemporaryDirectory
    import uvicorn
    root = logging.getLogger()
    previous = list(root.handlers)
    with TemporaryDirectory(prefix='kibo-log-check-') as directory:
        handler, path = configure_session_log(directory)
        try:
            def emit(text):
                handler.handle(logging.LogRecord('session-check', logging.WARNING, '', 0, text, (), None))
                handler.flush()
            emit('重配置前')
            uvicorn.Config(app=lambda *args: None, log_level='warning')
            closed_by_configuration = handler.stream is None
            emit('重配置后')
            handler.close()
            emit('关闭后重开')
            text = path.read_text(encoding='utf-8')
            return {'ok': closed_by_configuration and all(value in text for value in ('重配置前', '重配置后', '关闭后重开')),
                    'scope': 'temporary_logging_only', 'uvicorn_closed_handler': closed_by_configuration,
                    'no_game_io': True, 'existing_logs_untouched': True}
        finally:
            root.removeHandler(handler)
            handler.close()
            root.handlers = previous
