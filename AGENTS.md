<!--
Copyright (c) Recommenders contributors.
Licensed under the MIT License.
-->

# 仓库贡献指南

## 项目结构

Python 包位于 `recommenders/` 目录下。请按功能将代码放入相应的子目录。

- `datasets/` 存放数据加载和划分工具。
- `models/` 存放推荐算法的实现。
- `evaluation/` 存放评估指标的实现。
- `tuning/` 存放超参数搜索工具。
- `utils/` 存放通用辅助函数。

`examples/` 下按编号排列的子目录包含 Jupyter 示例笔记本。API 文档位于 `docs/`。测试按用途组织在 `tests/` 下，共用的 pytest 夹具（fixture）定义在 `tests/conftest.py` 中。测试流程图与[测试指南](tests/README.md)位于同一目录。

## 本地构建、测试与运行

激活 Python 环境后，在仓库根目录运行以下命令。

- `python -m pip install -e ".[dev]"` 以可编辑模式安装本项目，并安装 Black 和 pytest。开发 GPU 或 Spark 相关功能时，将安装参数分别替换为 `".[dev,gpu]"` 或 `".[dev,spark]"`。环境要求见 [SETUP.md](SETUP.md)。
- `python -m pip wheel . --no-deps -w dist` 构建 wheel 安装包并将其保存到 `dist/`。
- `jupyter notebook examples/00_quick_start/sar_movielens.ipynb` 打开 SAR 示例笔记本。
- `pytest tests/unit -m "not notebooks and not spark and not gpu and not experimental"` 运行常规 CPU 单元测试。

## 代码风格与命名规范

每级缩进使用 4 个空格。模块名和函数名采用 `snake_case`，类名采用 `PascalCase`，常量名采用 `UPPER_CASE`。在公开函数的文档字符串中，按需使用 `Args` 和 `Returns` 小节说明参数和返回值。

新建模块时，从同目录的 Python 文件中复制开头两行版权及 MIT 许可声明。使用 `black --check` 检查修改过的 Python 文件。

## 测试规范

在 `tests/unit/recommenders/` 下按源码包的目录结构组织单元测试。测试文件命名为 `test_<module>.py`，测试函数命名为 `test_<behavior>`。修复缺陷前，先编写测试复现问题，并确认测试在修复前会失败。测试应覆盖 `top_k=0` 等边界情况，比较浮点数时使用 `pytest.approx`。

根据测试类型添加 `@pytest.mark.gpu`、`@pytest.mark.spark` 或 `@pytest.mark.notebooks` 标记。将新增测试加入相应的 `pr_gate`（拉取请求检查）或 `nightly`（夜间测试）分组。分组配置见 `tests/test_groups.yml`。

新增模型时，请编写单元测试，在 `examples/` 中提供演示训练过程的笔记本，并为该笔记本编写功能测试。

## 提交与拉取请求

从 `staging` 分支创建工作分支，例如 `username/fix_top_k`。沿用近期提交的风格，用简短的祈使句概括变更。每次提交都要添加签署声明，例如 `git commit -s -m "Return empty results when top_k is zero"`。

提交拉取请求时，将目标分支设为 `staging`。按照 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md) 说明问题和解决方案，链接相关议题，列出参考资料，并确认测试和文档已同步更新。
