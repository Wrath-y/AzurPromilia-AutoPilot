"""会话日志生命周期回归；临时目录与真实logging/Uvicorn配置，无服务/游戏IO。"""
import logging
import logging.config
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import uvicorn
from src.core.logger import configure_session_log


class SessionLoggingContracts(unittest.TestCase):
    def setUp(self):
        directory=TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.handlers=[]
        self.before=list(logging.getLogger().handlers)
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for handler in self.handlers:
            logging.getLogger().removeHandler(handler);handler.close()
        logging.getLogger().handlers=self.before

    def session(self):
        handler,path=configure_session_log(self.root)
        self.handlers.append(handler)
        return handler,path

    def emit(self,handler,text):
        handler.handle(logging.LogRecord('session-test',logging.WARNING,'',0,text,(),None))
        handler.flush()

    def test_uvicorn_reconfiguration_can_reopen_session_log(self):
        handler,path=self.session()
        self.emit(handler,'重配置之前')
        uvicorn.Config(app=lambda *args:None,log_level='warning')
        self.assertIsNone(handler.stream)
        self.emit(handler,'重配置之后')
        text=path.read_text(encoding='utf-8')
        self.assertIn('重配置之前',text)
        self.assertIn('重配置之后',text)

    def test_closed_handler_reopens_without_truncating_history(self):
        handler,path=self.session();self.emit(handler,'历史内容')
        handler.close();self.emit(handler,'关闭后继续')
        self.assertIn('历史内容',path.read_text(encoding='utf-8'))
        self.assertIn('关闭后继续',path.read_text(encoding='utf-8'))

    def test_existing_name_collision_is_retried_without_overwrite(self):
        (self.root/'logs').mkdir()
        old=self.root/'logs/desktop-fixed-collision.log';old.write_text('保留旧证据',encoding='utf-8')
        with patch('time.strftime',return_value='fixed'),patch('uuid.uuid4',side_effect=[SimpleNamespace(hex='collision'),SimpleNamespace(hex='unique')]):
            _,path=self.session()
        self.assertNotEqual(path,old)
        self.assertEqual(old.read_text(encoding='utf-8'),'保留旧证据')

    def test_multiple_sessions_have_distinct_files(self):
        _,first=self.session();_,second=self.session()
        self.assertNotEqual(first,second)
        self.assertTrue(first.is_file() and second.is_file())

    def test_concurrent_emit_after_configuration_is_not_lost(self):
        handler,path=self.session()
        uvicorn.Config(app=lambda *args:None,log_level='warning')
        errors=[]
        def write(index):
            try:self.emit(handler,f'并发日志-{index}')
            except BaseException as exc:errors.append(str(exc))
        threads=[threading.Thread(target=write,args=(index,)) for index in range(12)]
        for thread in threads:thread.start()
        for thread in threads:thread.join(2)
        self.assertFalse(errors)
        text=path.read_text(encoding='utf-8')
        self.assertEqual(text.count('并发日志-'),12)

    def test_application_configures_log_after_server_before_boot(self):
        text=(Path(__file__).resolve().parents[1]/'app_desktop.py').read_text(encoding='utf-8')
        self.assertLess(text.index('server = _start_server(app, port)'),text.index('_handler, session_log = configure_session_log(root)'))
        self.assertLess(text.index('_handler, session_log = configure_session_log(root)'),text.index('runtime.boot_async()'))


    def test_logging_probe_uses_temporary_directory_and_preserves_existing_logs(self):
        from src.core.logger import session_logging_smoke
        path=self.root/'old.log';path.write_text('已有日志',encoding='utf-8')
        result=session_logging_smoke()
        self.assertTrue(result['ok'])
        self.assertTrue(result['uvicorn_closed_handler'])
        self.assertTrue(result['no_game_io'])
        self.assertEqual(path.read_text(encoding='utf-8'),'已有日志')
