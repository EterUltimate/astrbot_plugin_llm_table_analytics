#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""install.py — AstrBot 插件安装脚本

自动将插件安装到 AstrBot 的插件目录。
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def get_astrbot_plugin_path() -> Path:
    """获取 AstrBot 插件目录路径。"""
    # 优先使用环境变量
    env_path = os.environ.get("ASTRBOT_PLUGIN_PATH")
    if env_path:
        return Path(env_path)

    # 默认路径: ~/.astrbot/data/plugins
    home = Path.home()
    default_path = home / ".astrbot" / "data" / "plugins"
    return default_path


def install_plugin(source_dir: Path, plugin_name: str) -> Path:
    """安装插件到 AstrBot 插件目录。

    Args:
        source_dir: 插件源码目录
        plugin_name: 插件目录名

    Returns:
        安装后的插件路径
    """
    plugin_path = get_astrbot_plugin_path()
    target = plugin_path / plugin_name

    print(f"📂 AstrBot 插件目录: {plugin_path}")
    print(f"📦 插件名称: {plugin_name}")
    print(f"📂 源码目录: {source_dir}")

    # 创建插件目录
    plugin_path.mkdir(parents=True, exist_ok=True)

    # 清理旧版本
    if target.exists():
        print(f"🗑️  清理旧版本: {target}")
        shutil.rmtree(target)

    # 复制文件
    print("📥 安装中...")
    shutil.copytree(source_dir, target)

    print(f"✅ 安装完成: {target}")
    return target


def main() -> int:
    """主入口。"""
    # 获取脚本所在目录（插件根目录）
    script_dir = Path(__file__).parent.parent.resolve()
    plugin_name = "astrbot_plugin_llm_table_analytics"

    try:
        target = install_plugin(script_dir, plugin_name)
        print(f"\n🎉 插件已安装到: {target}")
        print("\n请重启 AstrBot 以加载插件。")
        return 0
    except Exception as e:
        print(f"\n❌ 安装失败: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
