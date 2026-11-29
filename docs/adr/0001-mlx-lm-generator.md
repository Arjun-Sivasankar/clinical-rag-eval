# 1. Serve the generator with MLX-LM on a Mac mini

Date: 29 November 2026. Status: accepted.

## Context

M3 needs a small open model behind an OpenAI-compatible chat API, for answers, query rewriting
and RAGAS. The retrieval work (M1, M2) ran on a laptop with an RTX 5060 (8 GB), and the first plan
was vLLM on the same laptop. Its 16 GB of RAM was almost full, so vLLM was never started there.

A Mac mini (Apple M4, 16 GB of memory shared by the CPU and GPU) is available. It has no CUDA.
Renting a GPU is out of scope.

## Options

1. **vLLM on the laptop.** It's built for many requests at once, but there isn't enough free RAM.
2. **MLX-LM on the Mac mini.** It runs on the Apple GPU and has an OpenAI-compatible server. Its
   own documentation says the server isn't meant for production.
3. **llama.cpp on the Mac mini.** It has a server with the same API, but uses GGUF files. It
   wasn't tried, because MLX-LM worked.

## Decision

Serve `mlx-community/Qwen3-1.7B-bf16` (Apache-2.0, converted from `Qwen/Qwen3-1.7B`) with MLX-LM
0.32.2 on the Mac mini, using `make serve-mlx`:

- It listens on `127.0.0.1:8081` only. The server has only basic security checks, so it must not
  be reachable from the network. Port 8080, its default, is left free for a FHIR server.
- By default, the server lets any website read its replies, and loads (and downloads) whatever
  model a request names. So only its own origin may read replies, and it runs with
  `HF_HUB_OFFLINE=1`: it can load only models that are already in the cache.
- `make serve-mlx` checks that the model is revision `9cd6692855d3e06772228e9a962b2606359b2d24`.
- It handles one request at a time (`--decode-concurrency 1 --prompt-concurrency 1`) and keeps at
  most two prompts in its cache (`--prompt-cache-size 2`), to limit memory on a 16 GB machine.
- Qwen3's thinking mode is turned off per request, with
  `chat_template_kwargs: {"enable_thinking": false}`. All clients send it. The benchmark fails
  if any reply contains reasoning. A RAGAS run checks one reply before it starts.
- Every request sends `<|endoftext|>` as a stop string. Qwen3 stops on `<|im_end|>` and
  `<|endoftext|>`, but the MLX conversion lacks the `generation_config.json` that lists both, so
  the server only knows the first. In a first run of 1,000 query rewrites, 11 ran on past
  `<|endoftext|>` into unrelated text (#38). Rewriting, generation, judge and
  benchmark results now count replies with special tokens. RAGAS results can't, because RAGAS
  doesn't return the evaluator's raw replies.
- MLX-LM has its own virtual environment, so its dependencies stay separate from the project's.

The model isn't quantized (bf16), as first planned for vLLM. It takes about 3.4 GB on disk.

## Consequences

- The client code doesn't change: MLX-LM and vLLM both serve `/v1/chat/completions`.
- Speed and memory are for this Mac, for one request at a time. They aren't vLLM results, and say
  nothing about many requests at once. They never share a table with the laptop's numbers. The
  measurements are in `results/m3_server_mlx_qwen3-1.7b-bf16.json`.
- Retrieval also runs on the Mac for M3, so latencies can't be compared with M1 and M2. Every
  comparison in M3 needs a baseline measured on the Mac too.
- The same model and prompt may give slightly different text on another server or chip, even
  at temperature 0. Two benchmark runs on this Mac gave slightly different answer lengths.
- A website open on the same machine can still send the server simple requests, although it can't
  read the replies. MLX-LM has no option to block that, so stop the server when it isn't needed.
