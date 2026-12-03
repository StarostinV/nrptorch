# Devices and dtypes

Everything runs on the device given to `NRPT(..., device=...)`: states, random
numbers, density evaluations, swaps and counters. `device="cuda"` uses the
current CUDA device; `"cuda:1"` selects one. The densities you pass must
accept and return tensors on that device.

Random numbers come from separate `torch.Generator` objects on the sampler's
device (initialization, reference refresh, local moves, swaps), seeded from
`seed`. Do not expect a CPU run and a GPU run with the same seed to give the
same draws.

## dtype

`dtype` (default `torch.float32`) is the dtype of states, densities and random
numbers. The ladder is built in float64 and cast to `dtype`; it must remain
strictly increasing from 0 to 1 after the cast, otherwise `NRPT` raises.
Counters and statistic accumulators use float64 (float32 on MPS).

`sampler.sample(..., store_device=...)` chooses where the `(S, B, D)` draws are
stored, for example `"cpu"` for long runs on a GPU with little free memory.

## CPU or GPU

The following measurements are from the benchmark suite (RTX 3060, float32).

![GPU throughput](../figures/fig_throughput.png)

* On the GPU the time per sweep is nearly constant (1.7-2 ms) from 8 to 16,384
  states for a cheap density: extra temperatures and ladders are almost free
  until the density saturates the device.
* For such a cheap density the CPU is still faster at the sizes measured
  (0.7-1.3 ms up to 2,048 states).
* The GPU pays off for expensive densities: with a 3.2M-parameter MLP it
  stays flat up to about 2,048 states, where it is about 17x faster than the
  CPU.
* In a one-seed screen, ESS per second kept rising up to K = 256 temperatures,
  far beyond the CPU rule of thumb K = 2 Lambda.
* Current overhead is eager PyTorch kernel launches (an NRPT sweep takes
  2.0 ms vs 0.67 ms for plain RWM at 512 states); compilation is planned.

"States" here means ladders times temperatures.

## Memory

A run holds `B * K * D` state values plus the cached log densities. The draws
returned by `sample` take `S * B * D` values. Gradient explorers also build
an autograd graph for the density evaluation; use
`GeometricPath(..., grad_chunk=n)` to bound it
([Local explorers](explorers.md)).
