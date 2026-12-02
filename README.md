# DeepSeek V4.1 Flash：4卡6000D方案导航

[简体中文](#zh) · [English](#en)

<a id="zh"></a>

## 简体中文

这里整理两套可**独立clone、独立部署**的DeepSeek-V4.1-Flash-1017方案。每个仓库的README集中说明背景、完整部署步骤、配置、测试口径、结果和参考来源；代码与证据另外存放。**2026-12-02当前部署采用Flare；BRRR作为已验证的独立方案保留。** 两套配方使用相同四张卡时需先停用另一套，不包含自动切换或自动回退。

### 方案目录

| 方案 | 独立教程与代码 | 技术栈 | 保留配方的代码C1／C16 | 上下文／槽位／共享KV |
| --- | --- | --- | --- | --- |
| BRRR | [BRRR完整教程](https://github.com/aeternums/deepseek-v41-flash-rtx6000d-brrr#zh) | vLLM fork＋B12X融合解码＋DSpark7＋Engram页缓存 | 548／2226 token/s | 1M／16／约146万token |
| Flare＋CSF191 | [Flare完整教程](https://github.com/aeternums/deepseek-v41-flash-rtx6000d-flare#zh) | Python侧准备CUDA Graph＋Flare／Helios Rust服务＋FlashInfer/b12x＋CSF＋DSpark7 | 601／2724 token/s | 1M／16／约944万token |

BRRR列是**11月22日已发布配方**的同配置各档最好成绩，可来自不同批次；Flare列是**12月2日采用配置**的五轮代码测试。这里用于方案定位，不是同日单变量A/B，不能直接据此计算框架提升百分比。C1为解码中位速率，C16为共同解码窗口合计，均不是一般对话平均速度。Flare另有持续文本C1／C8／C16约370／1025／1560 token/s；各仓库分开列出单路、多路prefill及长短混合结果。

### 分别clone

```bash
git clone https://github.com/aeternums/deepseek-v41-flash-rtx6000d-brrr.git
git clone https://github.com/aeternums/deepseek-v41-flash-rtx6000d-flare.git
```

只需clone选择的方案。模型权重、编译核心、签名私钥和运行缓存不放在Git仓库中，按对应教程下载／构建。仓库均提供中英双语完整说明，语言目录可直接跳转。

### 选择边界

BRRR保留vLLM生态接口和原有部署方式；Flare偏向已准备核心、较大缓存池和高吞吐，但本配方固定temperature1／top_p1。Flare已验证两条独立近1M历史继续生成时容纳8个冷短请求及4个图像请求；这不等于16条1M同时驻留。

**Flare冷长预填充曾达到86℃，持续满载散热未通过。** 教程保留温控停机与事故标记，不宣传24小时满载稳定，也不把短时吞吐外推为全天产量。完整限制、质量验证、签名和复刻包装未重新做空缓存GPU构建的边界见Flare教程。

旧版 [`brrr/`](brrr/) 文件路径保留以兼容已有链接；新维护入口为上方两个独立仓库。社交媒体分享稿不存放在这些GitHub仓库中。

---

<a id="en"></a>

## English

Two **independently cloneable and deployable** DeepSeek-V4.1-Flash-1017 recipes for four RTX6000D GPUs. Each repository provides a complete bilingual README covering architecture, deployment, settings, measurement definitions, results, limitations, and primary sources. Code and synthetic evidence are separate. **The December2 deployment uses Flare; the qualified BRRR recipe remains available.** Stop one before using the same four GPUs with the other. No automatic switching or rollback is supplied.

| Recipe | Independent repository | Stack | Published code C1 / C16 | Context / slots / shared KV |
| --- | --- | --- | --- | --- |
| BRRR | [Complete BRRR guide](https://github.com/aeternums/deepseek-v41-flash-rtx6000d-brrr#en) | vLLM fork, B12X fused decode, DSpark7, Engram page cache | 548 / 2226 token/s | 1M / 16 / ~1.46M tokens |
| Flare + CSF191 | [Complete Flare guide](https://github.com/aeternums/deepseek-v41-flash-rtx6000d-flare#en) | Python preparation, CUDA Graph cores, Flare/Helios Rust serving, FlashInfer/b12x, CSF, DSpark7 | 601 / 2724 token/s | 1M / 16 / ~9.44M tokens |

BRRR reports the November22 published profile's best recorded cells across batches; Flare reports five-round cells for the December2 adopted profile. This navigation table is not a same-day controlled A/B. Do not compute a framework gain from it. C1 is the median decode rate; C16 is aggregate within the common decode window. Neither predicts general chat speed. Flare's separate sustained-text fixture measured approximately370 /1025 /1560 token/s at C1 /C8 /C16. Each guide also reports single/multi-stream prefill and mixed workloads.

```bash
git clone https://github.com/aeternums/deepseek-v41-flash-rtx6000d-brrr.git
git clone https://github.com/aeternums/deepseek-v41-flash-rtx6000d-flare.git
```

Clone only the recipe you need. Weights, generated cores, private signing keys and caches are downloaded or built locally. BRRR preserves the vLLM deployment model. This Flare profile offers a larger shared cache and prepared-core serving, but fixes temperature1/top-p1. Two independent near-1M histories with eight cold short requests and four images were validated; sixteen independent1M histories were not.

**Flare cold long-context prefill reached86°C; continuous full-load cooling remains unqualified.** The guide retains protective stopping and an incident marker. No24-hour full-load stability or guaranteed daily token-output claim is made. Read the complete limitations, including first-build packaging validation scope, in the Flare guide.

The original [`brrr/`](brrr/) paths remain for old links. The two independent repositories above are the maintained entry points. Social-media drafts are not included on GitHub.
