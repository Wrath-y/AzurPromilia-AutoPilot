"""任务配置兼容：按声明生成增量补丁，保留原有键和值。"""
from pathlib import Path

from src.core.file_util import get_relative_path, read_json_file, write_json_file

_NO_MIGRATION = object()


def _rewrite_task(task_class_name, directory, update):
    filename = task_class_name + '.json'
    target = (Path(directory) / filename if directory is not None
              else Path(get_relative_path('configs', filename)))
    document = read_json_file(str(target), default=None)
    if not isinstance(document, dict):
        return
    changes = update(document)
    if changes:
        write_json_file(str(target), document | changes)


def migrate_config_file_keys(task_class_name: str, migrations: dict[str, str], *, directory=None) -> None:
    """旧名与新名互补；原文件已有任一键时不覆盖它的值。"""
    if migrations:
        def missing_aliases(document):
            pairs = list(migrations.items())
            lookup = dict(pairs)
            lookup.update((new, old) for old, new in pairs)
            return {lookup[key]: document[key] for key in document
                    if key in lookup and lookup[key] not in document}
        _rewrite_task(task_class_name, directory, missing_aliases)


def apply_value_migrations(config: dict, value_migrations: dict) -> tuple[dict, bool]:
    """按登记顺序执行转换；哨兵表示不生成该项，其余返回值原样保存。"""
    modified_keys = []
    for key in value_migrations:
        converted = value_migrations[key](config, key)
        if converted is _NO_MIGRATION:
            continue
        config.update({key: converted})
        modified_keys.append(key)
    return config, bool(modified_keys)


def migrate_config_values(task_class_name: str, value_migrations: dict, *, directory=None) -> None:
    """转换仅写入新补丁；无变化时不触发文件写入。"""
    if value_migrations:
        def converted_values(document):
            working = dict(document)
            _, changed = apply_value_migrations(working, value_migrations)
            if not changed:
                return {}
            return {key: working[key] for key in value_migrations if key in working
                    and (key not in document or working[key] != document[key])}
        _rewrite_task(task_class_name, directory, converted_values)


def merge_bool_options(option_keys: dict):
    """将已出现的旧布尔选项汇入缺失的多选键，原始选项键继续保留。"""
    choices = tuple(option_keys.items())

    def convert(document, destination):
        available = [(label, document[source]) for label, source in choices if source in document]
        if destination in document or not available:
            return _NO_MIGRATION
        return [label for label, selected in available if selected]

    return convert
