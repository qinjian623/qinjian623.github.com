---
layout: post
title: BEVLaneDet 的非官方实现
---
[*Link:*](https://zhuanlan.zhihu.com/p/2118295568644568287)

由于论文发布后的种种原因，我们的代码在短暂公开后即关闭。GitHub Issue 下也一直有复现相关的讨论，大部分都有一个点左右的差异。

本来已经是几年前的工作，我自己都已经不怎么关注。但是 GitHub 上的 SunlifeV（[github.com/SunlifeV](https://github.com/SunlifeV)）最近完成了独立复现，并且提供了代码和权重：

[github.com/SunlifeV/BEV-LaneDet](https://github.com/SunlifeV/BEV-LaneDet)

[Repo 本身的 README](https://github.com/gigo-team/bev_lane_det#readme) 已经 ref 到他的复现 repo: [github.com/SunlifeV/BEV-LaneDet](https://github.com/SunlifeV/BEV-LaneDet)

从指标上看，已经达到并超过了我们当时的实验结果。有过复现论文经历的，都会明白完全复现论文的难度和复杂度。当然，新的时代有了 AI 辅助。

十分感谢 SunlifeV 对一个已经属于 “老登” 算法的持续关注和投入。

---

最近半年我的精力一直在一阶段端到端算法的研发和上车，最近可能也会开源一部分组里的工作。不过暂时不会是 AI Planner 相关的内容。
