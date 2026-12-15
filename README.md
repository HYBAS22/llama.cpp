# llama.cpp for GTX 1050 Ti (sm_61)

Upstream llama.cpp + patches for Pascal. Built and tested on a 1050 Ti 4 GB / i5-7400 / 16 GB RAM, Windows.

## What's changed

- CUDA graphs enabled on sm_61.
- Custom DP4A flash attention kernel + sparse prefill routing for Qwen4 (big prefill win).
- Lop3-based MMQ/vecdot tweaks, DP4A few-row MMQ.
- Optional large pages for pinned memory (`GGML_LARGE_PAGES=1`).

## Removed / not included

- Other CUDA architectures — build is sm_61 only.
- Most FA quant combos — only q4_0/q8_0 KV (+ f16/bf16/f8) are compiled in.
- Dev-branch experiments: op profiler, route tracing, lazy moe-cache clear, FA skip/nosmem/batch64 variants (measured slower or broken).
- Upstream README moved to `README-UPSTREAM.md`.

## Build (Windows)

Needs CUDA 12.9.x and MSVC vcvars 14.44.

```bat
cmake -S . -B build -G Ninja -DCMAKE_MAKE_PROGRAM=<ninja.exe> -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build -j 4 --target llama-server llama-bench llama-perplexity
```

## Qwen4-35B-A3B on 4 GB

```
-ngl 99 --cpu-moe -fa on -t 4 -tb 4
-c 32768 -ctk q8_0 -ctv q8_0
-ub 1024 --cache-ram 0 --load-mode none --lazy-mode on
-ot per_layer_token_embd=CPU
--moe-cache-mib 512 --moe-cache-cpu-share 0
```

Measured (GSQ IQ3_XXS): ~12-13 tok/s decode, ~180 tok/s prefill warm at 32K context. 
Close background apps first.