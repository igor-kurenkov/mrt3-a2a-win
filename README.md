# MRT3 A2A on Windows / RTX 4060 Ti 16 GB

**English:** PyTorch/CUDA port of Magenta RealTime 3 (audio-to-audio live accompaniment)
that runs in real time on consumer Ada hardware: W4A16 weight quantization
(`_weight_int4pack_mm`, group size 32) plus CUDA graphs on all three stages
(encoder / LM / decoder). Measured 34 ms p50 (quality mode) and 28 ms p50
(low-latency mode) per 40 ms frame. The Windows audio host is implemented as
well: WASAPI exclusive, 0 underruns in 30-second sessions, 175–193 ms
end-to-end estimate with driver buffers.

---

Исследовательский проект: запуск **MRT3 A2A** (live audio-to-audio
аккомпанемент) на Windows и потребительской NVIDIA Ada (RTX 4060 Ti 16 ГБ)
в реальном времени.

Модель — PyTorch-порт [`magenta-community/magenta-realtime-3`](https://huggingface.co/magenta-community/magenta-realtime-3),
сверенный токен-в-токен с JAX-оригиналом. Ничего из MLX не портировалось:
`.mlxfn` работает только на macOS.

## Статус

| Часть | Состояние |
|---|---|
| Модель на CUDA, стриминг, реальное время | ✅ решено |
| Квантизация int4 + CUDA-графы | ✅ решено, бит-в-бит с eager |
| Windows-хост (WASAPI exclusive, ring buffer, MMCSS) | ✅ работает, 0 underrun за 30 с |

## Замеры (40 мс бюджет на кадр, 25 fps)

| Режим | p50 | p95 | p99 | max | VRAM |
|---|---:|---:|---:|---:|---:|
| bf16, граф LM | 53.3 | 54.8 | — | 55.5 | 4.9 / 6.2 ГБ |
| **int4 big + depth bf16, все графы** | **33.95** | **37.48** | 38.27 | 40.08 | 6.28 / 6.63 ГБ |
| int4 big + depth, все графы | 28.19 | 29.46 | 29.97 | 31.11 | 6.33 / 6.68 ГБ |

Качество относительно bf16 (teacher-forced, 40 кадров): big-int4 — top-1 83.7%,
KL 0.0272, y-cos 0.9962; big+depth-int4 — top-1 71.5%, KL 0.1087.

300 кадров, бит-в-бит: токены 100%, аудио `maxdiff 0.0`.

Хост (SADES Dazzle, WASAPI exclusive, block 480):

| Конфигурация | p50 | p95 | underrun за 30 с |
|---|---:|---:|---:|
| lowlatency, файл→выход, очередь 3 | 30.2 | 33.7 | 0 |
| lowlatency, микрофон→выход, очередь 4 | 30.2 | 34.6 | 0 |
| quality, файл→выход, очередь 2 | 35.7 | 41.8 | 20 мс |

Оценка сквозной задержки — 175 мс (микрофон) / 193 мс (файл) с учётом
очереди, одного алгоритмического кадра и драйверов.

## Запуск

Нужны веса из HF (4.5 ГБ):

```bash
huggingface-cli download magenta-community/magenta-realtime-3 \
  --local-dir weights
```

```powershell
$py = "..\mrt3-probe-cu130\.venv\Scripts\python.exe"

# quality: big int4, depth bf16, все графы
$env:DEPTH_INT4="0"; $env:FRAMES="300"; $env:WARM="100"
& $py probe\probe_int4_allgraph.py

# low-latency: big + depth int4
$env:DEPTH_INT4="1"
& $py probe\probe_int4_allgraph.py

# живой драйвер: устройства и 30-секундная сессия
& $py -m host.app list
& $py -m host.app live --out 22 --input-wav audio\input.wav --seconds 30 `
      --mode lowlatency --blocksize 480 --buffer-frames 3
```

Окружение: Python 3.10, torch 2.14.1+cu130, torchao 0.18.0, sounddevice 0.5.6.

## Структура

```
audio/                   input.wav + 3 эталонных WAV (слушать)
code/mrt3_torch/         PyTorch-порт модели
host/                    Windows-хост: engine_rt, audio_io, app, rings, metrics
host/PLAN.md             архитектура и цифры хоста
host/LOOPBACK.md         кабельный loopback: схема, настройки, чтение цифр
host/loopback.ps1        обёртка: .\host\loopback.ps1 -Out 26 -In 27
logs/                    логи прогонов
out/                     сгенерированные файлы (в git не входят)
probe/                   probe_*.py, qbench*.py, download.py
results/                 сырые JSON-замеры и покадровые задержки
REPORT_RU.md             полный отчёт (русский)
HANDOFF.md               передача контекста: решения, грабли, итоги хоста
```

`probe/probe_int4_allgraph.py` — финальный пайплайн (int4 + все CUDA-графы);
`probe/probe_int4_quality.py` — teacher-forced качество int4 vs bf16;
`probe/qbench*.py` — микробенчмарки ядер int8/FP8/int4.
Скрипты пишут результаты в `results/`, аудио — в `out/` (оба пути от корня
репозитория, поэтому запускать можно из любого каталога).

## Документы

- [`REPORT_RU.md`](REPORT_RU.md) — отчёт с методикой, разбивкой по стадиям,
  сравнением форматов квантизации и вердиктом.
- [`HANDOFF.md`](HANDOFF.md) — передача контекста: решения, грабли и итоги
  хоста.
- [`host/PLAN.md`](host/PLAN.md) — архитектура хоста, живые замеры и выводы.
- [`host/LOOPBACK.md`](host/LOOPBACK.md) — кабельный loopback: как подключить
  выход ко входу и измерить реальную задержку тракта.

## Лицензии и атрибуция

- Код этого репозитория и производный `code/mrt3_torch/` — **Apache-2.0**
  (см. [`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Веса модели — **CC-BY-4.0**, в репозиторий не входят.
- Проект не аффилирован с Google и Magenta; название «Magenta» используется
  только для указания происхождения модели.
