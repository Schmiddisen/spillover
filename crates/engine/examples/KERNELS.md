# Trying faster kernels

`cargo run --release --example kernels -- <folder> [case] [rounds] [seconds]` runs each kernel at
the shapes the networks use, built-in and with the shader of the same name from the folder,
taking turns. It prints the time of both and compares every bit they write. Shaders are read
when the program starts a case, so no build is needed between two tries.

- `-` as the folder runs the built-in ones against themselves. What differs then is noise.
- `SPILLOVER_GPU=<part of its name>` picks the GPU.
- `SPILLOVER_PLAIN=half` gives up matrix units, so that `matmul_plain.wgsl` runs.
- `SPILLOVER_WIDE=1` uses `matmul_wide.wgsl` and `attention_wide.wgsl` on other GPUs without
  matrix units than AMD's, `SPILLOVER_WIDE=0` uses the plain ones on AMD's.
- The last column is a hash of what the built-in kernel wrote. The inputs are always the same,
  so on one GPU and driver it can be compared between two builds or settings.
- `SPILLOVER_KERNELS=<folder>` uses the shaders of a folder in the whole program, and
  `SPILLOVER_PROFILE=1` prints the time per kernel.

Bits stay the same as long as every sum adds the same numbers in the same order and rounds in
the same places. Where numbers are read from, how many invocations share the work and what is
copied to workgroup memory can all change.
