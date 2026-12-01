# SFM-Kernel

Deferred to WP5.

This directory reserves a place for Triangle Attention, Triangle Multiplication, and diffusion kernels. The first structure-training release does not add Triton or CUDA kernels here.

Kernel work starts after the Protenix training step exists. The measurement that matters is full-model step time and peak memory on the target NVIDIA GPU, compared with the upstream reference operators. A standalone microbenchmark is not the acceptance test.
