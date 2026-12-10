# HANDOFF: MRT3 A2A на Windows / RTX 4060 Ti 16 GB

Файл для новой сессии. Прочитай его целиком + `REPORT_RU.md`. Этого достаточно,
чтобы продолжить без истории чата.

Дата: 2026-12-10. Автор предыдущей сессии: агент + пользователь (igork).

---

## 0. TL;DR

**Модель и минимальный Windows-хост работают.**

MRT3 A2A (big + depth) на PyTorch/CUDA укладывается в реальное время на 4060 Ti:

| Режим | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|
| bf16, граф LM | 53.3 | 54.8 | — | 55.5 |
| **int4 big, depth bf16, все графы** | **33.95** | **37.48** | **38.27** | **40.08** |
| int4 big+depth, все графы | 28.19 | 29.46 | 29.97 | 31.11 |

Хост (WASAPI exclusive, 48 kHz stereo, block 480, MMCSS, SPSC-кольца) проверен
30-секундными сессиями:

- lowlatency, файл→выход, очередь 3 кадра: 30.2 / 33.7 мс, **0 underrun**;
- lowlatency, микрофон→выход, очередь 4: 30.2 / 34.6 мс, **0 underrun/overrun**;
- оценка сквозной задержки: **175 мс** (mic) / **193 мс** (файл) с драйверами.

Quality-режим на этой машине маргинален (35–39 мс p50 при фоновой нагрузке).
Дальше: кабельный loopback, 30-минутная сессия, вынос аудио-пути из Python.
Реализация и цифры — §6.6, `host/PLAN.md`.

---

## 1. Что где лежит

Рабочая папка: `C:\Users\igork\Documents\Default Project\mrt3-probe`

```
mrt3-probe/
  REPORT_RU.md                  итоговый отчёт (русский, с цифрами)
  HANDOFF.md                    этот файл
  host/                         Windows-хост: engine_rt, audio_io, app, rings, metrics
  host/PLAN.md                  план, архитектура и результаты хоста
  probe_int4_allgraph.py        ФИНАЛЬНЫЙ пайплайн: int4 big + все графы
  probe_int4_quality.py         teacher-forced качество int4 vs bf16
  probe_int4_enc.py             интеграция графа энкодера
  probe_dec_graph_safe.py       отладка graph-safe декодера
  probe_int4.py / probe.py      ранние замеры (bf16, int4, breakdown)
  qbench*.py                    микробенчмарки ядер (int8/FP8/int4)
  results*.json                 сырые цифры (см. раздел 3)
  results_host_*.json           метрики хоста: exactness, live, null-прогоны
  lat_int4_allgraph*.json       покадровые задержки (300 кадров)
  probe_int4_*.log              логи прогонов
  input.wav                     8.0 s, 48 kHz stereo — вход
  out_bf16.wav                  эталон bf16 (3.2 s)
  out_int4_allgraph.wav         quality-режим (12 s)
  out_int4_allgraph_depthq.wav  low-latency (12 s)
  code/mrt3_torch/              PyTorch-порт модели (НЕ менять без причины)
    engine.py                   A2AEngine: state, process, capture, _lm_step
    mrt3.py                     Dense, Attention, depth_logits_step
    spectrostream.py            streaming decoder + _s_istft + state dict
    spectrostream_encoder.py    stft_forward, forward_features, rvq_encode
    convert.py                  конвертация весов
  weights/                      НЕ В РЕПО (см. раздел 2)
  .venv/                        НЕ В РЕПО
```

Окружения:
- `C:\Users\igork\Documents\Default Project\mrt3-probe-cu130\.venv` — **рабочее**:
  torch 2.14.1+cu130, torchao 0.18.0, CUDA 13.0. Все финальные цифры отсюда.
- `C:\Users\igork\Documents\Default Project\mrt3-probe\.venv` — старое
  (torch 2.11+cu128), только для истории.

Веса (4.5 ГБ, в git не кладём):
- `weights/mrt3_base.safetensors` (4.30 ГБ) — big + depth
- `weights/spectrostream.safetensors` (0.23 ГБ) — кодек
- Источник: `magenta-community/magenta-realtime-3` на Hugging Face.
  Код Apache-2.0, веса CC-BY-4.0 (нужна атрибуция; бренд Magenta использовать нельзя).

---

## 2. Как запустить (проверка, что всё живо)

```powershell
Set-Location "C:\Users\igork\Documents\Default Project\mrt3-probe"
$py = "C:\Users\igork\Documents\Default Project\mrt3-probe-cu130\.venv\Scripts\python.exe"

# quality-режим (big int4, depth bf16), 200 измеренных кадров из 300
$env:DEPTH_INT4="0"; $env:FRAMES="300"; $env:WARM="100"; $env:LAT_DUMP="1"
& $py probe_int4_allgraph.py

# low-latency (big+depth int4)
$env:DEPTH_INT4="1"
& $py probe_int4_allgraph.py

# разбивка по стадиям (CUDA events)
$env:DEPTH_INT4="0"; $env:FRAMES="120"; $env:WARM="100"; $env:PROFILE="1"
& $py probe_int4_allgraph.py
```

Ожидаемо (~3 c на загрузку, ~40 c на прогон):
`all_graph p50 ≈ 34` (quality) / `≈ 28` (depth), `tokens_equal_pct 100`,
`audio_maxdiff 0.0`, `vram_allocated ≈ 6.3 GB`.

**Важно:** перед замером не запускай ничего параллельно. Фоновый CPU-процесс
поднимал p95 с 37 до 54 мс. GPU должен выйти на клоки (525 → 2745 МГц):
именно поэтому WARM=100.

---

## 3. Сырые результаты

| Файл | Что внутри |
|---|---|
| `results_int4_allgraph.json` | quality: normal vs all_graph, VRAM, bit-exactness |
| `results_int4_allgraph_depthq.json` | то же для big+depth int4 |
| `results_stages_int4_allgraph_prof.json` | enc/lm/dec/d2h/gpu_total (p50/p95/p99/max) |
| `results_stages_int4_allgraph_depthq_prof.json` | то же, depth-int4: LM 26.12 → 20.29 |
| `results_int4_quality.json` | teacher-forced top-1/top-5/KL/y-cos |
| `results_int4_enc.json` | интеграция графа энкодера |
| `results_int4.json`, `results.json` | ранние int4 / bf16 baseline |
| `lat_int4_allgraph.json`, `lat_int4_allgraph_depthq.json` | покадровые задержки |

Ключевые цифры:
- bf16 baseline: process 56.6/58.1 мс; LM 42.5, enc 7.1, dec 8.4; VRAM 4.93/6.19.
- Практическая полоса GPU: 186–189 ГБ/с (не 288 паспортных).
- Разбивка quality (полные клоки): enc 2.78, LM 26.12, dec 4.69, D2H 0.19,
  gpu_total 34.43.
- Разбивка depth-int4: enc 2.76, LM 20.29, dec 4.70, D2H 0.16, total 28.16.
- Качество big-int4 vs bf16: top-1 83.7%, top-5 0.85, KL 0.0272, y-cos 0.9962.
- big+depth-int4: top-1 71.5%, top-5 0.734, KL 0.1087, y-cos 0.9962.
- VRAM: 6.28–6.33 ГБ allocated, 6.63–6.68 ГБ reserved из 16.

---

## 4. Принятые решения (не пересматривать без причины)

1. **Не портировать MLX.** `.mlxfn` не работает на CUDA, хост upstream — macOS-only.
   База — PyTorch-порт `magenta-community/magenta-realtime-3` (token-exact с JAX).
2. **Weight-only int4 (W4A16), group size 32**, `_weight_int4pack_mm` +
   `torchao.groupwise_affine_quantize_tensor`. int8 и FP8 замерены и хуже — см. §5.
3. **CUDA-графы на всех трёх стадиях.** Это главный ускоритель (41.5 → 34.0 мс).
   Декодер для этого переписан на graph-safe состояние.
4. **Два режима продукта:** quality (big int4 + depth bf16) и low-latency
   (big + depth int4). Начинать с quality.
5. **Rust/C++ хост модель не ускорит** (она GPU-bound). Он нужен только для
   аудио/упаковки — и не на этом этапе.

---

## 5. Квантизация: почему int4/gs=32 (готовый ответ на вопрос «почему не int8/FP8»)

Модель **weight-traffic-bound**, не FLOPs-bound: batch 1–2, контекст ~12,
GEMV-форма. Активации крошечные — квантизовать их бессмысленно.

| Формат | Замер | Вывод |
|---|---|---|
| int8 | `_int_mm` требует m>16; `_weight_int8pack_mm`/torchao: relerr ~0.9%, но 0.15–0.5× от bf16 | медленнее bf16 |
| FP8 | per-tensor `_scaled_mm`: relerr ~3.8%, 1.2–4.7× только на больших matmul; rowwise/blockwise на Ada не поддерживается (`Invalid scaling configuration`, `CUBLAS_STATUS_NOT_SUPPORTED`; blockwise нужен CUDA ≥12.9 и всё равно падает) | на GEMV не окупается |
| int4 | 2–8× на микробенчмарках, relerr весов ~7.9% при gs=32 | лучший вариант |
| FP4/NVFP4 | только Blackwell (sm_100+) | на Ada нет |

gs=32 лучший по качеству; 64/128 чуть хуже и не быстрее.
Дальше квантизация не поможет: после int4 трафик ~1.7 ГБ/кадр (≈9 мс на
186 ГБ/с), остальное — сотни мелких ядер. Следующий рычаг — fusion/compile,
и GPTQ/AWQ для качества.

---

## 6. ЗАДАЧА: минимальный Windows-хост

### 6.1. Что уже есть

`probe_int4_allgraph.py` содержит рабочий поток обработки одного кадра:
эмуляция входа → `g_enc.replay()` → установка `eng.s_cond`/`s_forced` →
`eng.graph.replay()` → `g_dec.replay()` → копирование аудио на CPU.
Это эталон. Хост = обёртка вокруг него, но **без per-frame numpy и без
синхронизаций, которых можно избежать**.

Известные места, которые в хосте надо переделать:
- `np.concatenate` на каждый кадр → кольцевой буфер-тензор на GPU,
  фиксированный размер `ENCODER_WINDOW * FRAME`, запись срезом.
- `.cpu().numpy()` на каждый кадр → `copy_` в заранее выделенный pinned buffer +
  одна синхронизация на кадр (или двойная буферизация).
- Прогрев: первый кадр отбрасывается, `_tail` обнуляется, `_warm = 4`
  (`DECODER_LOOKAHEAD * TOTAL_TIME_STRIDE`). Это уже исправлено — не сломать.

### 6.2. Архитектура (минимум, который надо написать)

```
[WASAPI exclusive / ASIO, 48 kHz, stereo, float32]
   audio callback thread (MMCSS "Pro Audio", high priority)
        ├── push входные сэмплы в input ring (lock-free, SPSC)
        └── pop выходные сэмплы из output ring; при нехватке — silence + счётчик underrun
                    ▲
                    │  (атомарные индексы, без мьютексов в колбэке)
                    ▼
   worker thread (GIL свободен во время CUDA-вызовов)
        loop: ждать, пока в input ring ≥ FRAME сэмплов
              → GPU-шаг (как в probe)
              → результат в output ring
```

Требования:
- Никакой аллокации/локов/логирования в аудио-колбэке.
- Никаких `torch.*` вызовов из аудио-колбэка вообще.
- Ring buffer на numpy-массивах фиксированного размера, индексы через
  `threading`-free примитивы (`ctypes` + `Interlocked`-семантика или
  обычные int в CPython — их достаточно из-за GIL, но колбэк всё равно не
  должен брать `Lock`).
- Метрики: счётчик underrun/overrun, гистограмма времени шага, p50/p95 за сессию.

### 6.3. Что использовать

- `sounddevice` (PortAudio): `sd.RawStream` + `WasapiSettings(exclusive=True)`,
  `blocksize` = 256/480/960, `latency='low'`. Проверить, что устройство
  поддерживает 48 kHz stereo в exclusive.
- ASIO — через тот же `sounddevice` при наличии ASIO-драйвера
  (`sd.AsioSettings`). Не обязателен для MVP.
- MMCSS: `ctypes.windll.avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ...)`.
- Процесс: `SetPriorityClass(HIGH_PRIORITY_CLASS)`, поток воркера —
  `THREAD_PRIORITY_HIGHEST` (не REALTIME, иначе можно подвесить систему).

### 6.4. Критерии приёмки (MVP)

1. 30 минут непрерывной сессии, **0 underrun**, 0 overrun.
2. Сквозная задержка измерена loopback'ом (клик на выход → запись на вход):
   ожидание ~100–130 мс, из них ~34 мс обработки.
3. `p95` шага ≤ 38 мс за сессию (quality-режим), без единого кадра > 45 мс.
4. Нет роста VRAM за сессию (проверить на 30 мин — термотротлинг/утечки).
5. Запуск одной командой: `python -m host.app --device "...\n"`.

### 6.5. Порядок работ

1. **Headless-цикл без аудио** — вынести шаг из `probe_int4_allgraph.py` в
   `host/engine_rt.py` с GPU-кольцевым буфером (без numpy per-frame).
   Проверить: те же 34 мс и bit-exact vs probe.
2. **Loopback-харнесс** (файлы → ring → файлы), замерить, что ring не добавляет
   задержки и не теряет сэмплы.
3. **WASAPI exclusive** через `sounddevice`, сначала «монитор» (вход → выход
   без модели), потом с моделью.
4. **Метрики и защита**: underrun-политика (тишина vs повтор последнего кадра),
   лог сессии.
5. **MVP-UI**: консоль достаточно (`--device`, `--mode quality|lowlatency`,
   счётчики). GUI — потом.

Оценка: 3–5 дней на шаги 1–4, если не воевать с драйверами.

### 6.6. Статус: реализовано и измерено (2026-12-10)

Код — в `host/`, подробности и свежие цифры — `host/PLAN.md`.

| Файл | Роль |
|---|---|
| `host/engine_rt.py` | `RealtimeEngine`: один CUDA-граф enc+cond+LM+dec, GPU-окно энкодера со shift внутри графа, pinned 15 KB H2D/D2H, один event wait на кадр; `reset/step/step_timed` |
| `host/rings.py` | SPSC ring на numpy; `write_drop_oldest`, `read_into`, `read_frame`, `write_mono_drop_oldest` |
| `host/audio_io.py` | WASAPI exclusive/shared, MMCSS, раздельные InputStream/OutputStream, null-backend |
| `host/metrics.py` | сессионные метрики + `mark()` (игнор стартовых xrun) |
| `host/app.py` | CLI `list/render/live/latency`; prime очереди перед стартом |
| `host/verify_exact.py` | пруф бит-в-бит против eager |
| `host/PLAN.md` | архитектура, цифры, выводы |

Ключевые результаты (30-секундные сессии, SADES Dazzle, exclusive):

| Конфигурация | p50 | p95 | underrun |
|---|---:|---:|---:|
| lowlatency, wav→выход, очередь 3 | 30.22 | 33.74 | 0 |
| lowlatency, mic→выход, очередь 4 | 30.19 | 34.55 | 0 (0 overrun) |
| quality, wav→выход, очередь 2 | 35.66 | 41.75 | 20 мс |
| quality, wav→выход, очередь 3 | 37.38 | 42.16 | 150 мс |

- Драйвер (exclusive, block 480): вход 12.0 мс, выход 12.7 мс.
- Оценка сквозной задержки: **175 мс** (mic) / **193 мс** (wav) с учётом
  очереди, одного алгоритмического кадра и драйверов.
- Bit-exactness после выноса в `engine_rt`: 300 кадров, audio maxdiff 0.0,
  токены 100% (`results_host_exact_quality.json`).
- VRAM 6.48 GB allocated / 6.95 peak reserved, стабильно 30 с.

Запуск:

```powershell
$py = "C:\Users\igork\Documents\Default Project\mrt3-probe-cu130\.venv\Scripts\python.exe"
$env:PYTHONPATH = "C:\Users\igork\Documents\Default Project\mrt3-probe"

& $py -m host.app list
& $py -m host.app live --out 22 --input-wav input.wav --seconds 30 `
      --mode lowlatency --blocksize 480 --buffer-frames 3
& $py -m host.app live --out 22 --in 23 --seconds 30 `
      --mode lowlatency --blocksize 480 --buffer-frames 4
& $py -m host.verify_exact --frames 300 --warm 100
```

Что осталось из критериев §6.4:

1. 30 минут: пока только 30 с; 0 underrun достигнут на lowlatency.
2. Loopback: нужен кабель выход→вход; акустически микрофон выход не слышит.
3. p95 ≤ 38 мс: lowlatency да (33.7–34.6), quality нет (42–46 при фоне).
4. VRAM: 30 с стабильно, 30 минут — не проверено.
5. Одна команда: да, `live`.

Практический вывод: **продуктовый режим на этой машине — lowlatency**;
quality требует выноса аудио-пути из Python (GIL на 10-мс колбэках).

---

## 7. Грабли (проверено, не наступать)

- `Attention.o` семантически `[out, in]`, forward делает `ctx @ o.t()`.
  Поэтому паковать надо `pack(o.t())`, а не `pack(o)` (q/k/v — наоборот).
- Декодер: оригинал делает `st[key] = view_of_cat`, т.е. состояние указывает
  на тензор, созданный *вне* графа — граф это «замораживает» на состоянии
  capture. Работает только с постоянными буферами, обновляемыми на месте.
- `_s_conv2d` / `_s_conv_transpose` должны читать состояние **до** обновления
  (cat, потом copy). Ветка `t >= ctx` vs `t < ctx` фиксируется при capture.
- Eager-декодер на первом вызове обрезает 4 выходных кадра и не запускает iSTFT;
  граф запускает. Поэтому `_tail` надо обнулить после отброшенного первого
  replay, а `_warm` по умолчанию = 4, не 0.
- Энкодер: сравнивать выходы только после `replay()` — иначе ложный mismatch.
  Полный граф со STFT/FFT бит-точен (maxdiff 0, коды 96/96).
- Free-running token match (~6.6%) — **не** метрика качества. Только
  teacher-forced top-1/KL/y-cos.
- Разброс между прогонами 5–10% из-за клоков. Цитировать диапазоны, не одно число.
- Замеры на 40 кадрах бессмысленны: GPU не успевает выйти на клоки.
- `latency_ms()` после `stop()` возвращает 0: поток уже закрыт. Снимать задержку
  сразу после `start()` (в `app.py` так и сделано).
- Дуплексный `sd.Stream` на разных WASAPI endpoint'ах даёт 24/34 мс и общий
  колбэк; раздельные `InputStream`/`OutputStream` — 12.0/12.7 и два потока.
- Микрофон SADES моно: открывать вход с `channels=1` и дублировать в stereo
  (`write_mono_drop_oldest`), иначе `PaErrorCode -9998`.
- С живым микрофоном `--buffer-frames` — только верхняя граница: воркер
  пейсится входом (1920 сэмплов строго раз в 40 мс), очередь оседает на prime
  минус стартовый забор драйвера. С файловым входом очередь доходит до target.
- `SampleRing.available()` — в кадрах; делить на `FRAME` (1920) для 40-мс
  блоков, не на 48000.
- Первый прогон после простоя: GPU на 210 МГц, p50 врёт на +5–7 мс; греть
  100 кадрами (WARM) и не мерить при фоновой нагрузке.
- `verify_exact.py`: не переиспользовать имя `m` под минимум длин — в старом
  коде оно затирало число кадров в `tokens_frames_equal_pct` (0.05% при 100%
  совпадении). Исправлено.

---

## 8. Задержка и лицензии (для продукта)

- Алгоритмическая задержка: вход отстаёт на 1 кадр, лид 8 кадров (320 мс),
  3 структурных кадра, `virtual_capacity=6144`. Итого ~100–120 мс от входа
  до соответствующего выхода + обработка. Это аккомпанемент, не «унисон».
- Код Apache-2.0, веса CC-BY-4.0 → атрибуция в UI/доках.
- Бренд/имя Magenta использовать нельзя.
