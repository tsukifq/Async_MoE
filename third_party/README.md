# Engineering component sources

`DeepEP`、`DeepGEMM` 和 `sglang` 是固定提交的 Git 子模块，直接维护当前通信、计算与服务实现。

```bash
git submodule update --init --recursive
python tools/check.py
```

当前版本以 Git submodule 指针为准。组件均使用项目 fork；不要按旧实验文档切换到历史版本。

开发时先从组件当前 checkout 建立分支、提交组件源码，再更新外层 gitlink 和锁定清单。详见 [开发说明](../docs/DEVELOPMENT.md)。
