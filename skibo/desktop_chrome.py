"""无边框窗口控制；不接触引擎，关闭仍触发原生closing保护。"""
class DesktopChrome:
    def __init__(self, window):
        self.window = window
        self.maximized = False
        window.events.maximized += self._maximized
        window.events.restored += self._restored

    def _maximized(self, *_args):
        self.maximized = True

    def _restored(self, *_args):
        self.maximized = False

    def command(self, action):
        if action == 'minimize':self.window.minimize()
        elif action == 'maximize':
            if self.maximized:self.window.restore()
            else:self.window.maximize()
        elif action == 'close':self.window.destroy()
        else:raise ValueError('未知窗口操作')
        return {'ok': True, 'maximized': self.maximized}
