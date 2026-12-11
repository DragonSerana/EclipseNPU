# CI 版本 pin 决策

## 背景

本地 MLIR 是源码构建的，不是 apt 装的。CI 如果换一套 MLIR，TableGen、pass 名、生成代码都可能不一样，本地绿了 CI 不一定绿。所以先把版本钉死。

## 固定的版本

- LLVM/MLIR 源码：`/home/serana/mlir/llvm-project`
- commit：`a67efda258fa73c7b6b915fb31b8412b800a15e9`
- install 路径：`/home/serana/mlir/llvm-project/install`
- FileCheck：`/home/serana/mlir/llvm-project/build/bin/FileCheck`
- clang-format：`/home/serana/mlir/llvm-project/install/bin/clang-format`
- lit：`~/.local/bin/lit`

## 决策（2026-12 定稿）

- **CI 构建方式：Docker 镜像（GHCR）**。`build-image.yml` 用 `Dockerfile.ci` 把 pin 住的
  LLVM/MLIR 源码构建进镜像，`ci.yml` 只做 `docker run` + 编译本项目 + 跑三关，
  **不在 CI 里重建 LLVM**。
- **镜像怎么存**：`ghcr.io/<repo>/eclipse-ci:<LLVM_COMMIT>`，tag 就是 pin 的 commit，
  升级 = 换 tag，回滚 = 换回去。
- **MLIR 是否每次重建**：否。镜像里 `/usr/local` 是 install 树、`/llvm-project/build/bin`
  是 FileCheck/not；`LLVM_INSTALL_DIR`/`MLIR_INSTALL_DIR`/`FILECHECK`/`NOT` 由 `ci.yml` 注入。
- **升级策略**：不追上游；只有显式改 pin 时才换版本（同时换 `env.LLVM_COMMIT` 和镜像 tag）。

## 需要记录的理由

- 构建时间：全量 LLVM 构建是小时级，CI 每次重建不可接受 → 镜像预构建。
- 可复现性：镜像 tag = commit，本地 `ci-pin` 记录同一 commit；TableGen/pass 名不会漂。
- 成本：GHCR 公开包免费；镜像只在 `build-image.yml` 手动/定期跑。

## 待办（已完成）

- [x] 在 CI 里跑一次 pin 后的构建，确认和本地一致（`scripts/run-tests.sh`）
- [x] 把 install / FileCheck / clang-format 路径写进 CI 配置（`ci.yml` 的 env）
- [x] 把上面的"待定"补成实际选择（本节）

> 注意：`scripts/run-tests.sh` 跑的是 **check-eclipse / check-golden / check-accuracy 三关**，
> 所以任何"本地三关绿、CI 红"的情况，先怀疑 pin 不一致，再怀疑测试依赖了本地路径。
