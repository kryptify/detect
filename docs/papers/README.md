# YOLO26 papers

Background reading for this project, stored here so it is available offline. Every paper is published
under the [Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
and is included unmodified; only the file names were changed.

| File | Read it for |
|---|---|
| `ultralytics-yolo26-official-paper.pdf` | how YOLO26 works, from its authors: NMS-free head, no DFL, MuSGD, ProgLoss, STAL, COCO results |
| `yolo26-architecture-overview.pdf` | a layer-by-layer architecture diagram reconstructed from the source code |
| `yolo26-architectural-enhancements-benchmarking.pdf` | an independent overview with edge benchmarks, export formats and INT8/FP16 quantization |
| `yolo26-edge-deployment-raspberry-pi5-aquaculture.pdf` | Raspberry Pi 5 CPU speed of YOLO26n/s/m, and how many training images each model size needs |
| `yolo26-cuh-tomato-ripeness-greenhouse-frontiers.pdf` | tomato ripeness detection (unripe, turning, ripe) with YOLO26n in greenhouses |

## Sources and attribution

1. Glenn Jocher, Jing Qiu, Mengyu Liu, Shuai Lyu, Fatih Cagatay Akyon, Muhammet Esat Kalfaoglu.
   *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models.* arXiv:2606.03748v1, 2026.
   <https://arxiv.org/abs/2606.03748> — CC BY 4.0.
2. Priyanto Hidayatullah, Refdinal Tubagus. *YOLO26: A Comprehensive Architecture Overview and Key
   Improvements.* arXiv:2602.14582v1, 2026. <https://arxiv.org/abs/2602.14582> — CC BY 4.0.
3. Ranjan Sapkota, Rahul Harsha Cheppally, Ajay Sharda, Manoj Karkee. *YOLO26: Key Architectural
   Enhancements and Performance Benchmarking for Real-Time Object Detection.* arXiv:2509.25164v5, 2026.
   <https://arxiv.org/abs/2509.25164> — CC BY 4.0.
4. Rakesh Ranjan, Gajanan S. Kothawade, Kata Sharrer, Scott Tsukuda, Christopher Good. *Does YOLO26 Truly
   Offer Advantages Over Its Predecessors for Edge Deployment? A Benchmark Study in Aquaculture.*
   arXiv:2607.09835v2, 2026. <https://arxiv.org/abs/2607.09835> — CC BY 4.0.
5. Xiao Cui, Jisheng Liu, Yujin Guo, Jiayi Li, Enyu He, Kaijie Yang, Fuzhong Li. *Cross-level attention and
   lightweight feature extraction for improved tomato ripeness detection in complex greenhouse
   environments.* Frontiers in Plant Science 17:1974752, 2026. <https://doi.org/10.3389/fpls.2026.1974752>
   — CC BY 4.0.

Papers 2–5 are independent studies, not Ultralytics documentation. Their measurements were made with their
own datasets, hardware and software versions, so treat the numbers as guidance rather than guarantees.
