# IME-Model: Cross-Platform Ultra-Small CN-EN Context Prediction + Dynamic Per-User Engine

全端可用的中英混输输入法上下文预测超小模型完整方案与成品（**V3 同音对比重排 + FIM 强化版 + 三层动态个人习惯引擎 + PIME 原生 `ml.infer` 后端**）：从 15 GB 多源开源语料清洗、自研 12,288 字节回退中英 BPE 词表、RTX 5060 在线全词表 KL 蒸馏 + `<MID>` 聚焦 FIM & 整词拼音同音对比 QAT 精调，到零依赖纯 C11 SIMD 推理核心、纯 JS 浏览器运行时与 `pime-core` 原生后端 DLL 全链路落地。

---

## 一、成品模型双档规格（V3，同一套零依赖 C11 引擎无缝通吃）

所有模型均打包为**单文件 `.imebin` v1**（内嵌 12,288 词表与 BPE 合并表，64 字节对齐，支持原生 `mmap` 零拷贝、前缀 KV-Cache 跨按键复用与多用户共享同一只读权重）：

| 模型成品（V3） | 参数量 | 量化格式 | 单文件体积 | 60 题严格隔离同音/FIM 评测 | `gongshi` 六路消歧 | 中英混输 | PIME 端到端延迟（含 KV-Cache） | 适用平台 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`artifacts/export/ime_32m_pro_q4.imebin`** | **32.53M** | `Q4_G32` 骨干 + `W8` 词表 | **21.88 MB** | **58/60 (96.67%)** | **10/10 (100%)** | **10/10 (100%)** | **~1.33–3.53 ms/call** | **Windows / macOS / Linux 桌面端 & 旗舰手机** |
| **`artifacts/export/ime_5m_q4.imebin`** | **5.59M** | `Q4_G32` 骨干 + `W8` 词表 | **3.86 MB** | **54/60 (90.00%)** | **9/10 (90%)** | **10/10 (100%)** | **~0.77 ms/call** | **iOS 键盘扩展** / Web / 低端安卓 / 极速桌面 |
| **`artifacts/export/ime_5m_w8.imebin`** | **5.59M** | 全 `W8` | **5.61 MB** | **54/60 (90.00%)** | **9/10 (90%)** | **10/10 (100%)** | **~0.75 ms/call** | 移动端高精度极速档 |

> **V3 训练升级（`train/train_v3_homophone.py`）**：基于 365 万篇真实中文语料 × 15.3 万词 FMM 整词边界分词挖掘 **94.6 万条无子串污染真实同音上下文**（覆盖 8,625 个高频同音目标词），在 RTX 5060 上对 Pro V3 执行拼音同音对比重排 + FIM 联合 QAT 精调（56/60 → **58/60**，`gongshi` 六路公式/共识/公示/工时/公事/攻势 **10/10**），并由 Pro V3 作为教师对 Nano V3 在线蒸馏（49/60 → **54/60**，提升 +8.33pp）。

- **零依赖原生库（`-Wall -Wextra` 零警告）**：
  - `runtime/c/build/ime_engine.dll`：**169.9 KB**（含三层每用户动态个性化引擎 + 64 维 INT8 AVX2 kNN-LM + 自动 FIM 重叠裁剪）；
  - `runtime/pime_backend/build/pime_ml_ime.dll`：**197.5 KB**（直接对接 `pime-core` `pime_ml_backend_query` ABI + 内置 RFC 8949 CBOR 编解码器，兼容 Lua CBOR 字节串）。
- **数值精度对齐**：`PyTorch QAT_STE ↔ .imebin Q4` 最大误差 **`0.000000e+00`**；`C11 AVX2 ↔ 纯 JS (Node/Browser)` logits 最大偏差 **`2.04e-06`**。

---

## 二、V1 → V2 专项强化实测对比（FIM + 中英混输缩写 QAT SFT）

V2 在 RTX 5060 上对 Pro 与 Nano 执行了 **50% 词边界 `<MID>` 聚焦 FIM（带干净 `<EOS>` 停词）+ 50% 中英混输/缩写语料**的在线蒸馏 QAT SFT（`train/sft_fim_abbrevs.py`）：

### 1. 拼音/中英混输选词重排 & 自由光标 FIM 对比

| 评测项 | `Nano-5.5M` (V1) | **`Nano-5.5M` (V2)** | `Pro-32.5M` (V1) | **`Pro-32.5M` (V2)** |
| :--- | :---: | :---: | :---: | :---: |
| **24 题分层中英/拼音消歧 (`lp=0.65`)** | 18/24 (75.0%) | **22/24 (91.7%)** (+16.7pp) | 20/24 (83.3%) | **22/24 (91.7%)** (`raw 100.0%`) |
| **30 题对抗选词重排（总计）** | 24/30 (80.0%) | **28/30 (93.3%)** (+13.3pp) | 28/30 (93.3%) | **30/30 (100.0%)** |
| └ 其中：中英混输缩写 (`API/SQL/PPT/Docker/bug/...`) | 7/12 (58.3%) | **12/12 (100.0%)** (+41.7pp) | 10/12 (83.3%) | **12/12 (100.0%)** |
| └ 其中：纯中文同音词消歧 | 17/18 (94.4%) | 16/18 (88.9%) | 18/18 (100.0%) | **18/18 (100.0%)** |
| **10 题依赖右侧上下文的 FIM + 拼音重排** | 9/10 (90%) | 8/10 (80%) | 10/10 (100%) | **10/10 (100%)** |
| **自由 FIM：`"请把这份[|]发我邮箱"`** | 漏出长句不肯停 | **`"文档"`** (Top5: 文档/简历/合同/文件/报告) | `"简历翻译成中文。"` | **`"会议纪要"`** (干净 `<EOS>` 停词) |
| **自由 FIM：`"明天上午十点在[|]开会"`** | 置信度仅 ~6% | **`"会议室"`** (`会议 58%`) | 置信度 ~7% | **`"会议室"`** (`会议 50%`) |
| **自由 FIM：`"这个 bug 我已经[|]并提交了 PR"`** | 发散 | **`"改完"`** (`改 66%`) | 漏尾 | **`"改完"`** (`改 53%`) |
| **自由 FIM：`"把代码推到[|]仓库里"`** | 噪声 | **`" main "`** (`main 33% / dev 30%`) | 误答 `"OOM"` | **`" GitHub"`** (`G 28% / main 25%`) |
| **自由 FIM：`"I want to[|] a cup of coffee"`** | 发散 | **`" grab"`** | 发散 | Top5: `s / grab / make / buy / order` |

### 2. 全维度分层离线基准（V2 `artifacts/eval_report_v2.json` vs V1 `artifacts/eval_report.json`）

| V2 模型成品 | `zh` PPL / Hit@1 | `en` PPL / Hit@1 | `mixed` PPL / Hit@1 | `im_chat` PPL / Hit@1 | `code` PPL / Hit@1 | `Disambig` (`lp=0.65` / `raw`) | KSR@3 (中 / 混 / 英) | L1 私有词 2 次上屏排名 | PII 泄露 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IME-32.5M-Pro` V2 (Q4 21.9MB)** | 54.06 / 31.3% | **19.11 / 41.0%** | 53.00 / 32.2% | **21.73 / 39.9%** | **6.09 / 59.2%** | **91.7% / 100.0%** | **24.6% / 22.9% / 32.8%** | **第 5 → 第 1** | **0/5** |
| **`IME-5.5M-Nano` V2 (Q4 3.86MB)** | 136.97 / 23.0% | **31.06 / 34.6%** | 120.25 / 24.6% | **40.04 / 33.1%** | **10.22 / 51.4%** | **91.7% / 91.7%** | 15.1% / 14.8% / **26.6%** | **第 5 → 第 1** | **0/5** |
| `IME-5.5M-Nano` V2 (W8 5.61MB) | 138.22 / 23.0% | 31.38 / 34.7% | 121.02 / 24.5% | 40.71 / 32.9% | 10.38 / 51.2% | 91.7% / 91.7% | 14.9% / 14.5% / 26.4% | — | — |

> **坦诚权衡说明**：V2 将 50% SFT 算力投入词边界 `<MID>` FIM 停词与中英混输场景，因此在 **聊天 (`im_chat`) / 代码 (`code`) / 英文 (`en`) / 中英消歧 / 自由 FIM** 全面提升；`IME-5.5M-Nano` 因仅 5.5M 容量，纯中文长文百科 PPL（`zh`）较 V1（108.94）小幅上移至 136.97，而 `IME-32.5M-Pro` 则几乎无损（49.90 → 54.06）且全部消歧与 FIM 达满分。

---

## 三、三层动态个人习惯引擎（多用户完全隔离，零微调实时生效）

所有用户共享**同一份只读 `mmap` `.imebin` 基础模型**，每个用户只持有一份独立的 `ime_ctx_t` 状态与紧凑二进制档案（`IMEP0001`，典型体积 **1~80 KB**，可随账户或 `pime.store` 持久化）：

1. **L1A 动态个人词库 (`ime_user_lexicon_upsert` / `import_tsv` / `remove`)**：支持最多 `4,096` 条热词/私有人名/专业术语，按场景掩码（聊天/文档/代码/搜索）与词频动态加权，支持直接导入用户 TSV 词库或同步 PIME `pime-user-dict`。
2. **L1B 动态词级二元搭配 + 中英空格习惯自动学习 (`ime_user_bigram_upsert` / `ime_user_observe_commit`)**：
   - 实时记录“上屏词 → 下一词”习惯（最多 `2,048` 条），与 PIME `pime-learn-user-dict` 语义对齐；
   - 自动统计该用户中英混输是否习惯敲空格（`cn_en_space_pref ∈ [0, 1]`），并在 `ime_score_candidates` 中对英文候选自动做带空格/不带空格双路径打分，彻底消除不同用户书写风格偏差。
3. **L2 64 维 INT8 情景语义记忆 kNN-LM (`ime_predict_personalized` / `ime_score_candidates`)**：
   - 每次上屏将当前上下文隐状态压缩量化为 64 维 INT8 语义向量（单条仅占 ~124 B，最多 `1,024` 条环形槽位），AVX2 暴力检索耗时 `< 0.05 ms`；
   - 即使换了全新句式（如之前只打过 `"下午找林深"`，下次打 `"刚才找"` 或 `"明天上午找"`），仍能 1-shot 语义召回该用户专属词汇！
4. **瞬间退格撤销 (`ime_user_undo_last_commit`)**：用户误选上屏后按退格，立刻完整回滚 L1A/L1B/L2 写入，绝不污染个人档案。
5. **二进制个人档案导入/导出 (`ime_user_profile_export` / `import` / `save_file` / `load_file`)**：单次导出 `IMEP0001` 紧凑二进制块，重新加载即恢复完整个人习惯。

---

## 四、`E:\pime` 无侵入即插即用接入指南

无需修改 `pime-core` 任何一行 C++ 代码，`runtime/pime_backend/` 已按 `pime-core` 源码（`include/pime/backend.h`、`src/capabilities/ml/ml.cpp`、`src/core/host_bridge.cpp`、`src/host/lua/lua_instance.cpp`、`src/codec/manifest.cpp`）完整实现并通过 **7/7 项 ABI 与 Lua CBOR 线格式实测**：

### 1. 部署文件
1. **原生推理后端**：将 `runtime/pime_backend/build/pime_ml_ime.dll`（Linux/macOS 可用 `pime_ml_ime.c` 编译为 `libpime_ml_ime.so/.dylib`）放入 PIME 的 `backend_dir`（`MlHost` 会按 `engine: ime@1` 自动加载 `pime_ml_ime.dll` 并调用 `pime_ml_backend_query(1, &backend)`）。
2. **Lua 插件包**：将 `runtime/pime_backend/pime-neural-context/` 复制到 PIME 插件目录，并将模型文件放入插件资产目录：
   - `pime-neural-context/assets/models/ime_5m_q4.imebin`（默认极速档，3.86 MB，SHA-256 已写入 `manifest.yaml`）
   - `pime-neural-context/assets/models/ime_32m_pro_q4.imebin`（桌面旗舰档，21.88 MB，SHA-256 已写入 `manifest.yaml`）
3. **在 `chain.yaml` 中挂接**：
   - 将 `pime-neural-context` 置于 `pime-english-translate` / `pime-pinyin-rank` 之后、`pime-candidates-format` 之前，自动读取 `context.surrounding_before` / `surrounding_after` 完成候选重排与光标 FIM 预测；
   - 通过 `pime.store.get/set("ime_profile_v1", blob)` 将每个用户的动态个人习惯档案隔离持久化在各自用户的 `pime.store` 中。

### 2. 本地验证 PIME ABI 与多用户隔离
```bash
# 同时验证 Nano V2 (3.86MB) 与 Pro V2 (21.88MB) 的 7 项测试：
# (ABI 加载 / 3 用户完全隔离 / 个性化下一词 / L2 语义 kNN-LM / 退格撤销 / 二进制档案持久往返 / pime-core Lua CBOR 线格式)
python runtime/pime_backend/test_pime_backend.py runtime/pime_backend/build/pime_ml_ime.dll artifacts/export/ime_5m_q4.imebin
python runtime/pime_backend/test_pime_backend.py runtime/pime_backend/build/pime_ml_ime.dll artifacts/export/ime_32m_pro_q4.imebin
```

---

## 五、跨端编译与快速运行

```bash
# 1. Windows MinGW64 (AVX2 + FMA，-Wall -Wextra 零警告)
gcc -O3 -std=c11 -Wall -Wextra -mavx2 -mfma -shared -I runtime/c runtime/c/ime_engine.c -lm -o runtime/c/build/ime_engine.dll
gcc -O3 -std=c11 -Wall -Wextra -mavx2 -mfma -I runtime/c runtime/c/ime_engine.c runtime/c/bench_ime.c -lm -lpsapi -o runtime/c/build/bench_ime.exe
gcc -O3 -std=c11 -Wall -Wextra -mavx2 -mfma -shared -DPIME_BUILD_DLL -I E:\pime\pime-core\include -I runtime/c runtime/c/ime_engine.c runtime/pime_backend/pime_ml_ime.c -lm -o runtime/pime_backend/build/pime_ml_ime.dll

# 2. 运行原生 C11 基准与纯 JS 基准
./runtime/c/build/bench_ime.exe artifacts/export/ime_5m_q4.imebin
./runtime/c/build/bench_ime.exe artifacts/export/ime_32m_pro_q4.imebin
node runtime/js/bench_node.mjs artifacts/export/ime_5m_q4.imebin

# 3. macOS / Linux / Android NDK / iOS (自动启用 ARM64 NEON 或 AVX2)
clang -O3 -std=c11 -I runtime/c runtime/c/ime_engine.c runtime/c/bench_ime.c -lm -o bench_ime

# 4. WebAssembly (WASM SIMD128)
emcc -O3 -msimd128 -I runtime/c runtime/c/ime_engine.c -s EXPORTED_FUNCTIONS='["_ime_model_load_memory","_ime_ctx_create","_ime_ctx_feed_text","_ime_ctx_set_fim","_ime_predict_next","_ime_predict_personalized","_ime_predict_ghost","_ime_score_candidates","_ime_user_observe_commit","_ime_user_undo_last_commit","_ime_user_profile_export","_ime_user_profile_import"]' -o ime_engine.js
```

### 目录结构
```text
ime-model/
├── ime/                     # 模型架构 (model.py)、配置 (config.py)、.imebin 量化 (quantize.py)、前缀树与 L1 缓存 (personalize.py)
├── data/                    # 语料清洗 (build_corpus.py)、12K 词表训练 (train_tokenizer.py)、二进制打包 (prepare_tokens.py)
├── train/                   # 教师预训练、在线蒸馏、Pro-QAT、V2 FIM SFT、V3 同音对比 QAT (train_v3_homophone.py)、导出 (export_model.py)
├── eval/                    # 分层 PPL/Hit@K/MRR、中英消歧、KSR、L1 缓存、PII 审计 (benchmark.py)
├── runtime/
│   ├── c/                   # 零依赖纯 C11 SIMD 核心 + 三层动态每用户引擎 (ime_engine.h / ime_engine.c / bench_ime.c)
│   ├── js/                  # 零依赖 ES Module 浏览器/Node 运行时 (ime_engine.mjs / bench_node.mjs / demo.html)
│   └── pime_backend/        # E:\pime 原生 ml.infer 后端 (pime_ml_ime.c / test_pime_backend.py / pime-neural-context/)
└── artifacts/
    ├── tokenizer.json
    ├── eval_report.json     # V1 基准报告
    ├── eval_report_v2.json  # V2 基准报告
    └── export/              # 最终 V3 单文件成品模型 (ime_5m_q4.imebin, ime_5m_w8.imebin, ime_32m_pro_q4.imebin)
```
