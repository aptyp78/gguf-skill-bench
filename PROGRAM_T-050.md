# Программа тестирования: семейство Qwen4 + Flint v1.1 (gguf-skill-bench)

Дата: 2026-12-06. Стенд: gguf-skill-bench v1.2 (aptyp78/gguf-skill-bench). Решение владельца 06.12: Go установлен (1.27.4), Q8 в прогоне не участвует.

## Модели (все локально)

| # | Алиас | Модель | Файлы | Размер |
|---|-------|--------|-------|--------|
| 1 | qwen4-q4 | unsloth/Qwen4-35B-A3B UD-Q4_K_XL | 2 шарда | ~22.9 ГБ |
| 2 | apex-mini | IsValorum VAL-APEX MiniPlus V3 Abliterated | 2 шарда (шард2 = общий ngram-шард) | 26.7 ГБ |
| 3 | apex-nano | IsValorum VAL-APEX NanoPlus V3 Abliterated | 2 шарда (тот же ngram-шард2) | 23.8 ГБ |
| 4 | flint11 | unsloth/flint-v1.1 UD-Q4_K_XL | 1 файл | ~20 ГБ |
| — | qwen4-q8 | UD-Q8_K_XL | — | ОТЛОЖЕН (решение владельца 06.12: не влезает рядом с резидентной чат-моделью) |

Бенч поддерживает split GGUF нативно (find_models берёт 00001-of-XXXXX, mmproj пропускает) — каталоги-снапшоты HF передаются как есть.

## Среда

- llama-server / llama-bench: ~/.unsloth/llama.cpp/build/bin/ (--server-bin/--bench-bin)
- Go 1.27.4 (homebrew) — self-test пройден 06.12, категории go/agent доступны
- Порт 8080 свободен (серверы Studio на других портах — не трогаем)
- Чат-модель (qwen4-q4) резидентна: models_rss ~61 ГБ. Ворота lab/ram_probe.py, потолок 125 ГБ. Ворота перед каждой моделью прогона.

## Фазы

### Фаза 0 — подготовка (ВЫПОЛНЕНО 06.12)
1. Go установлен, `--self-test` пройден (грейдеры/контракты/профильная логика — все ✅).
2. Ветка t050-qwen4-flint-bench создана.

### Фаза 1 — quick-сигнал (4 модели, без Q8)
```
LLAMA_EXTRA_ARGS="-c 32768 --parallel 1 --reasoning off" \
./gguf_skill_bench.py <каталоги 4 моделей> --quick \
  --server-bin ~/.unsloth/llama.cpp/build/bin/llama-server \
  --bench-bin ~/.unsloth/llama.cpp/build/bin/llama-bench \
  --results-dir <lab>/results/T-050_quick
```
Последовательно, один сервер за раз; RAM-ворота перед каждой моделью.

### Фаза 2 — полный прогон (общий анализ)
Без --quick, все задания (теперь включая go/agent). Метрики: Skill, SkillW (1:2:3), транскрипты, детерминизм temp0.

### Фаза 3 — длинный контекст (сильная сторона Qwen4: 1M ctx)
`--cat needle` (фильтр категорий; фантомный `--only` удалён в 8b578c4) с `-c 131072`;
64k/128k при -c 32768 пропускаются по ctx-бюджету. KV на 128k — через ворота.

### Фаза 4 — скорость
Встроенный замер (warmup + медиана, TTFT) + llama-bench. Сверка с историей: apex ~100 tok/s (T-049), flint 115–130 tok/s (F-001), qwen3.6-q4 166 tok/s (T-004).

### Фаза 5 — анализ и решение
- Сравнительная матрица 4 модели × 10 категорий.
- Ключевые вопросы: (1) не хуже ли abliterated-версии baseline на агентных категориях (tools/struct/step/agent — роль fallback-субагента, T-049); (2) Flint v1.1 vs Qwen4-q4 на coder-профилях; (3) ctx-перевес Qwen4 на needle 64k+.
- --compare с прошлым прогоном (--regress-threshold 5).

## Риски и оговорки
1. ngram-шард у apex-mini/nano общий (blob ba7b81e4) — версии НЕ независимы в части эмбеддингов.
2. qwen4-q4 — резидентная чат-модель: отдельный прогон создаёт вторую копию весов (need ~33 ГБ, projected под вопросом — проверять воротами; альтернатива — baseline из исторических данных).
3. --reasoning off по умолчанию (apples-to-apples); reasoning on для step/agent — опциональная ось.
4. Не совмещать прогон с активным orchestre-прогоном (один GPU- потребитель за раз).
