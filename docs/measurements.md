# Measurements

`metalscope bench` on an M5 Max with 128 GB, and the date of each run. Runs of 2026-12-10, 2026-12-21, 2026-12-23 and
2026-12-24 were made overnight with the machine not in use.

## Writing speed

Tokens a second: a 300-token reply, the median of 3, each setting after a minute's rest. The lens sizes read 4 layers
(small), a third of the depth (medium, at most 16) and half of it (large, at most 24). Watched: at medium, `top`'s
board or attention screen following the reply.

| model | engine | run | tracing off | on, lenses off | on, small | on, medium | on, large | watched, board | watched, attention screen |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-23 | 131.5 | 127.5 | 112.9 | 102.9 | 97 | 101.5 | 98.3 |
| Flash Next oQ4e (MTP) | oMLX | 2026-12-21 | 51.3 | 44.9 | 43.1 | 39.9 | 37.4 | 39.7 | 39.3 |
| Qwen3.8 27B oQ4e (MTP) | oMLX | 2026-12-24 | 60.5 | 61.9 | 58.5 | 54.8 | 52.6 | 54.7 | 55.2 |
| Qwen3.5 2B 4bit | oMLX | 2026-12-24 | 311.9 | 287.1 | 246.6 | 229.2 | 221.9 | 227.8 | 226.1 |
| Qwen3.6 35B | oMLX | 2026-11-26 | 207 | 191 | 154 | 158 | 144 |  |  |
| Inkling 2 Mini oQ4e (MTP) | oMLX | 2026-12-24 | 102.7 | 95.1 | 90.1 | 79.8 | 73 | 78.7 | 79.2 |
| Mistral 5 Nano oQ4e (MTP) | oMLX | 2026-12-24 | 92.9 | 86.6 | 75.2 | 76.3 | 73.6 | 74.3 | 74.4 |
| Muse Glimmer 1.5 oQ4e | oMLX | 2026-12-24 | 32.3 | 31.2 | 29.3 | 29.2 | 28.5 | 29.3 | 28.9 |
| Flash Next Q4 (MTP) | ds4 | 2026-12-24 | 73 | 65.5 | 54.1 | 41.3 | 34.7 | 41.2 | 41.4 |
| Qwen4 35B A3B Q4_K (MTP) | ds4 | 2026-12-23 | 103.5 | 93.8 | 82.3 | 80.1 | 77.6 | 80 | 80.1 |
| DeepSeek V4.1 Flash 1017 | ds4 | 2026-11-29 | 20 | 20 | 19 | 18 | 18 |  |  |
| DeepSeek V4.1 Flash 1214 | ds4 | 2026-12-24 | 22.3 | 20.8 | 20.2 | 19 | 19.3 | 18.9 | 19 |
| Qwen3.5 2B Q4_K_M | llama.cpp | 2026-12-10 | 248.2 | 206.5 | 157.7 | 152.1 | 121 |  |  |
| Flash Next IQ4_NL | llama.cpp | 2026-12-10 | 54.7 | 48.1 | 42.4 | 36.8 | 35.2 |  |  |
| Qwen4 35B A3B Q8_0 | llama.cpp | 2026-12-24 | 80.8 | 72.2 | 65.2 | 59.6 | 55.4 | 59.5 | 59.6 |
| Qwen3.6 35B Q4_K_M | llama.cpp | 2026-12-02 | 115.6 | 102.8 | 89.2 | 76.2 | 70.4 |  |  |

## On request

Seconds: one word of a 300-token reply changed, until the new word shows; the engram inspection of a reply after a
conversation of each length (tokens).

| model | engine | run | word edit | engram, 1,000 | engram, 4,000 | engram, 16,000 | engram, 64,000 | engram, 128,000 |
|---|---|---|---|---|---|---|---|---|
| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-23 | 0.3 | 0.8 | 2.3 | 9.1 | 41 | 82 |
| Flash Next oQ4e (MTP) | oMLX | 2026-12-21 | 0.9 | 7.5 | 28 | 130 | 551 | 1174 |
| Qwen3.8 27B oQ4e (MTP) | oMLX | 2026-12-24 | 0.5 |  |  |  |  |  |
| Qwen3.5 2B 4bit | oMLX | 2026-12-24 | 0.2 |  |  |  |  |  |
| Qwen3.6 35B | oMLX | 2026-11-26 | 0.6 |  |  |  |  |  |
| Inkling 2 Mini oQ4e (MTP) | oMLX | 2026-12-24 | 0.4 |  |  |  |  |  |
| Flash Next Q4 (MTP) | ds4 | 2026-12-24 | 0.8 | 2.1 | 5.4 | 22 |  |  |
| Qwen4 35B A3B Q4_K (MTP) | ds4 | 2026-12-23 |  | 1.6 | 4.2 | 16 |  |  |
| DeepSeek V4.1 Flash 1017 | ds4 | 2026-11-29 | 14 | 41 | 44 | 120 |  |  |
| DeepSeek V4.1 Flash 1214 | ds4 | 2026-12-24 |  | 39 | 43 | 105 |  |  |
| Flash Next IQ4_NL | llama.cpp | 2026-12-10 | 0.6 | 3.5 | 10 | 47 |  |  |
| Qwen4 35B A3B Q8_0 | llama.cpp | 2026-12-24 |  | 1.8 | 4.8 | 20 |  |  |

## Memory

GB, oMLX's own count, what its memory guard acts on: the oMLX process's physical footprint as macOS counts it (less
graphics memory MLX has released), at least MLX's active memory, so the Python heap and CPU-side buffers too; during
a request MLX's part is a value cached by oMLX's scheduler. Sampled 4 times a second while one fresh prompt is read
and up to 128 tokens are written: idle before it, then the largest sample while reading (to the first piece of text)
and while writing (to the reply's end), tracing off and traced at medium. A largest sample is a lower bound on the
peak; –: no sample landed in that window (the reply ended first). Runs before 2026-12-22 also count the trace's save
in writing, traced, and their first row's idle and reading, off can hold what the step before left. ds4 and llama.cpp
have no such count.

| model | engine | run | prompt tokens | idle | reading, off | writing, off | reading, traced | writing, traced |
|---|---|---|---|---|---|---|---|---|
| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-23 | 79 | 60.0 | 60.0 | 60.4 | 60.3 | 61.1 |
| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-23 | 1,035 | 60.0 | 60.1 | 60.5 | 60.6 | 61.2 |
| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-23 | 4,003 | 59.9 | 61.9 | 60.3 | 62.0 | 60.9 |
| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-23 | 16,052 | 60.0 | 62.9 | 59.7 | 64.5 | 61.4 |
| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-23 | 65,470 | 60.0 | 64.3 | 63.4 | 67.0 | 65.2 |
| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-23 | 131,737 | 60.3 | 66.2 | 65.6 | 69.5 | 66.9 |
| Flash Next oQ4e (MTP) | oMLX | 2026-12-21 | 107 | 95.6 | 95.6 | 87.4 | 87.2 | 88.5 |
| Flash Next oQ4e (MTP) | oMLX | 2026-12-21 | 1,070 | 86.6 | 88.0 | 87.5 | 93.2 | 89.0 |
| Flash Next oQ4e (MTP) | oMLX | 2026-12-21 | 4,051 | 86.6 | 90.9 | 87.4 | 103.1 | 89.8 |
| Flash Next oQ4e (MTP) | oMLX | 2026-12-21 | 16,144 | 86.6 | 87.6 | 87.8 | 104.0 | 90.9 |
| Flash Next oQ4e (MTP) | oMLX | 2026-12-21 | 65,742 | 86.6 | 89.7 | 92.1 | 105.9 | 96.0 |
| Flash Next oQ4e (MTP) | oMLX | 2026-12-21 | 132,243 | 86.9 | 91.1 | 93.8 | 108.2 | 100.3 |
| Qwen3.8 27B oQ4e (MTP) | oMLX | 2026-12-24 | 109 | 17.6 | 17.6 | 18.4 | 17.8 | 18.8 |
| Qwen3.8 27B oQ4e (MTP) | oMLX | 2026-12-24 | 1,071 | 17.5 | 19.4 | 18.3 | 19.3 | 19.0 |
| Qwen3.8 27B oQ4e (MTP) | oMLX | 2026-12-24 | 4,051 | 17.4 | 20.3 | 18.7 | 21.4 | 20.0 |
| Qwen3.8 27B oQ4e (MTP) | oMLX | 2026-12-24 | 16,144 | 17.4 | 21.5 | 19.4 | 21.7 | 21.7 |
| Qwen3.5 2B 4bit | oMLX | 2026-12-24 | 68 | 2.4 | 2.4 | 2.5 | 2.4 | 2.5 |
| Qwen3.5 2B 4bit | oMLX | 2026-12-24 | 1,018 | 2.4 | 2.4 | – | 2.4 | – |
| Qwen3.5 2B 4bit | oMLX | 2026-12-24 | 3,975 | 2.4 | 3.0 | – | 2.8 | – |
| Qwen3.5 2B 4bit | oMLX | 2026-12-24 | 15,972 | 2.4 | 3.2 | – | 2.7 | – |
| Inkling 2 Mini oQ4e (MTP) | oMLX | 2026-12-24 | 68 | 17.9 | 17.9 | 18.3 | 18.2 | 19.9 |
| Inkling 2 Mini oQ4e (MTP) | oMLX | 2026-12-24 | 1,048 | 17.9 | 20.4 | 18.8 | 19.3 | 20.5 |
| Inkling 2 Mini oQ4e (MTP) | oMLX | 2026-12-24 | 3,977 | 17.9 | 22.1 | 19.3 | 21.1 | 21.3 |
| Inkling 2 Mini oQ4e (MTP) | oMLX | 2026-12-24 | 15,665 | 17.9 | 22.0 | 19.5 | 21.1 | 21.2 |
| Mistral 5 Nano oQ4e (MTP) | oMLX | 2026-12-24 | 66 | 55.5 | 55.5 | 55.9 | 55.5 | 56.8 |
| Mistral 5 Nano oQ4e (MTP) | oMLX | 2026-12-24 | 978 | 55.5 | 57.3 | 56.2 | 57.3 | 56.8 |
| Mistral 5 Nano oQ4e (MTP) | oMLX | 2026-12-24 | 3,722 | 55.4 | 59.1 | 56.2 | 59.1 | 56.5 |
| Mistral 5 Nano oQ4e (MTP) | oMLX | 2026-12-24 | 14,696 | 55.5 | 59.0 | 56.0 | 59.1 | 56.4 |
| Muse Glimmer 1.5 oQ4e | oMLX | 2026-12-24 | 203 | 19.6 | 19.7 | 19.7 | 19.7 | 19.7 |
| Muse Glimmer 1.5 oQ4e | oMLX | 2026-12-24 | 1,119 | 19.6 | 20.4 | 19.7 | 20.3 | 19.8 |
| Muse Glimmer 1.5 oQ4e | oMLX | 2026-12-24 | 3,877 | 19.6 | 20.6 | 19.8 | 21.2 | 19.9 |
| Muse Glimmer 1.5 oQ4e | oMLX | 2026-12-24 | 14,869 | 19.6 | 20.8 | 19.9 | 22.0 | 20.1 |
