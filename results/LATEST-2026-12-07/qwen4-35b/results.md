# Прогон gguf_skill_bench v1.3

Режим: общий анализ возможностей

## Возможности

| Model | Go | Html | Agent | Needle | Struct | Tools | Plan | Verify | Step | Ru | Skill | pp t/s | tg t/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002 | 100% | – | – | – | – | – | – | – | – | – | 100% | – | – |

## Профили llama-runner

| Model | root | auto | coder | deep | author |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002 | – | – | 100% | – | – |

_Значения со skip/infra исключены из знаменателей; покрытие профиля — в results.json._

## Окружение

```json
{
 "timestamp": "2026-12-07T21:31:02+03:00",
 "argv": [
  "./gguf_skill_bench.py",
  "/Users/arturoceretnyj/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL",
  "--server-bin",
  "/Users/arturoceretnyj/.unsloth/llama.cpp/build/bin/llama-server",
  "--bench-bin",
  "/Users/arturoceretnyj/.unsloth/llama.cpp/build/bin/llama-bench",
  "--server-args",
  "-c 32768 --parallel 1 --reasoning off",
  "--results-dir",
  "results/LATEST-2026-12-07/qwen4-35b",
  "--verbose-fails"
 ],
 "script_version": "1.3",
 "python": "3.9.6",
 "platform": "macOS-27.2.1-arm64-arm-64bit",
 "machine": "arm64",
 "cpu_threads": 18,
 "go_version": "go version go1.27.4 darwin/arm64",
 "server_bin": "/Users/arturoceretnyj/.unsloth/llama.cpp/build/bin/llama-server",
 "server_version": "version: 1.1.1-dev (build 13042, commit 68f578885)\nbuilt with AppleClang 21.0.0.21000101 for Darwin arm64 (Compiled by the Unsloth team)",
 "server_argv": [
  "/Users/arturoceretnyj/.unsloth/llama.cpp/build/bin/llama-server",
  "-m",
  "<model.gguf>",
  "--port",
  "8080",
  "--no-webui",
  "--alias",
  "<name>",
  "-c",
  "32768",
  "--parallel",
  "1",
  "--reasoning",
  "off"
 ],
 "bench_bin": "/Users/arturoceretnyj/.unsloth/llama.cpp/build/bin/llama-bench",
 "runner_config": "/Users/arturoceretnyj/.config/llama-runner/config.json",
 "profile": "",
 "gpu": "",
 "driver": "",
 "script_sha": "f4d5f0ac0f1bf1cb",
 "git_sha": "8d1779a7cddaf6b30a0e7a79fce8e2b7501fe9f0",
 "git_dirty": "1"
}
```

⚠ Прервано моделей: 1. Продолжить: --resume.
