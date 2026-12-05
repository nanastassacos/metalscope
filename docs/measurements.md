# Measurements

What was measured: Inkling 2's lenses, steering and word edit, what metalscope costs, the jobs' times and lens fits.

## Inkling 2

Inkling 2 (oMLX 0.8.3 on) runs its middle layers three times a token and has no single residual stream: its layers
here are its layer visits (48 on the Mini: layers 0 to 5, then 6 to 17 three times, then 18 to 23). The logit lens
reads the head's own mix at each visit: what the final norm and head would read had the model stopped there. The
Jacobian lens reads the state at each visit: the finished blocks, the running sum, and in a later pass the previous
pass's messages; not the first block, which is the token's own embedding and reads as the token just read. A lens fitted on 8 windows of the default text (13 to 17 min a window)
had the model's own next token in its top 10 at 0.31 of held-out positions against the logit lens's 0.26, the mean
of 47 visits (as the top word 0.14 against 0.12; at the 7 visits the job scores, 0.41 against 0.31; fitted on to 16
windows, 0.44). Which reads
better depends on the visit: the Jacobian lens through the second pass and the start of the third (0.41 against 0.15
in the second), the logit lens at the first 6 visits and in the last visits of each pass, where it climbs steeply.
Inside a pass the Jacobian lens changes little from visit to visit: most of its state is finished blocks and the
previous pass's messages, which stay as they are until the next block.

Concepts steer whole replies on Inkling 2, thinking included (`/concept learn`, `/steer NAME`). A concept's direction
is learned on each visit's running sum, and a push at a visit spans the rest of its block of 6 visits, each visit with
its own direction and dose. A dose is a multiple of the running sum's norm. The steer layer is one of two, picked per
concept by `concept learn`: the model's first visit, which every pass restarts from, or the first visit of the last
pass (30 on the Mini). Measured offline (replies sampled as the model's config asks): a voice
(Shakespearean) takes at the start at doses 0.2 to 0.3 with the task kept, and loses the answer when pushed late; a
topic or a mood (fluffy, joyful, oceans) takes late, over visits 30 to 35, at 0.15 to 0.6, and breaks replies at the
start from 0.3. A random direction of the same size does nothing at 0.3 in either place; the middle passes and the
later blocks do nothing, lose the answer or loop.

One word of a reply can be changed on Inkling 2 (the dock's LENS edit), as on the other models. The edit acts on
the running sum alone, over the last block's visits (42 to 46 on the Mini),
with the word's lens direction cut to the sum's part of the state. Measured on 80 next words (20 one-word answers, 60
words inside replies): removing the model's word there changed it in 74% (96% of the 52 it was less than
0.95 sure of), with 4.0 of its next 5 candidates still in the new top 5, and removing another word's direction
changed it in 3%. Over visits 18 to 44, the band the other models use, 62%; out of the whole state instead of the sum,
85% but with 3.1 of 5 kept, and junk tokens on the one-word answers. A swap (the new word pushed in at visit 44, the dose a
multiple of the running sum's norm there) made the new word the top one in 100% at the dock's dose of 0.7, with 2.3
of the model's next 5 candidates kept (94% and 3.4 kept at 0.35). Held on every token of a reply the same push has no dose
that works: nothing up to 0.25 (0 of 5 replies took the word), and at 0.35 one reply took it, two looped and two
ignored it: a word changes one token, on every model.

## What it costs

What it costs, from `metalscope bench` (an M5 Max with 128 GB; a 300-token reply, the median of 3, each
setting after a minute's rest; tokens a second). Tracing reads the lenses at one of three sizes, and that is most
of its cost (`-` `+` on LENS in the dock). The J-lens (else the logit lens) reads layers spread over the depth, the
last always: small 4, medium a third of the depth (at most 16, the default), large half (at most 24); on Flash Next 4,
16 and 24 of 48. The logit lens beside a J-lens reads the same layers and the model's last.

| | tracing off | on, lenses off | on, small | on, medium | on, large |
|---|---|---|---|---|---|
| Qwen3.5 2B, oMLX | 287 | 262 | 209 | 223 | 215 |
| Qwen3.6 35B, oMLX | 207 | 191 | 154 | 158 | 144 |
| Qwen3.8 27B (MTP), oMLX | 56 | 56 | 54 | 51 | 47 |
| Flash Next, oMLX | 48 | 43 | 30 | 20 | 16 |
| Qwen4 35B A3B (oQ8e, MTP), oMLX | 131 | 122 | 108 | 97 | 92 |
| Inkling 2 Mini (MTP), oMLX | 100 | 92 | 57 | 32 | 24 |
| Flash Next, ds4 | 70 | 65 | 52 | 40 | 34 |
| DeepSeek V4.1 Flash, ds4 | 20 | 20 | 19 | 18 | 18 |
| Qwen3.5 2B, llama.cpp | 245 | 205 | 157 | 152 | 121 |
| Qwen3.6 35B, llama.cpp | 116 | 103 | 89 | 76 | 70 |
| Flash Next, llama.cpp | 55 | 49 | 43 | 37 | 35 |
| Qwen4 35B A3B Q4_K_M, llama.cpp | 99 | 83 | - | 58 | - |
| Qwen4 35B A3B Q8_0, llama.cpp | 82 | 71 | - | 52 | - |

Measured 2026-11-26 on oMLX 0.8.3, Flash Next and Inkling 2 Mini on oMLX again on 0.8.4 (Inkling from 71 to 100
untraced) and Flash Next again on 0.8.5 2026-12-04; Qwen4 35B A3B on 0.8.5 2026-12-05 (oQ8e-mtp with MTP on, after
the MTP tracing fix, and the oQ6e's J-lens, 4, 13 and 20 of 40 layers; MTP off 120, 115, 99, 92, 87; on 2026-12-04,
MTP off, oQ4e 136, 122, 112, 104, 97 and oQ6e 125, 117, 102, 95, 90; `experiments/reports/qwen4-builds.md`,
`experiments/reports/mtp-tracing.md`). The Flash Next and Inkling 2 Mini rows (MTP on) predate that fix: likely
faster with lenses now, not re-measured; the two ds4 rows 2026-11-29 on ds4 b3f5018 (DeepSeek V4.1 Flash wrote 16
untraced on 5379c1c, Flash Next the same); the three llama.cpp rows 2026-12-02 on llama.cpp 918fe46 with the patch (Q4_K_M files for the 2B and
the 35B, which have no Jacobian lens there, so their lens sizes read the logit lens alone; ggml-org's IQ4_NL for
Flash Next, with its Jacobian lens; a 32k context); the two Qwen4 llama.cpp rows 2026-12-04 on 59b7165 with the
patch, not by `bench` (`experiments/reports/qwen4-precision.md`: after 120 s idle, median of 5; medium is the logit
lens at 14 layers and the oQ4e J-lens fitted on oMLX at 13; small and large not run). Tracing off measured again at the end of each run was within 8%
of the first, except Flash Next on ds4 (53 after 70: the Mac slowing under load, below). Inkling 2 Mini has a Jacobian
lens fitted on it (none ships), which reads each visit's whole state. On the 2B and the 35B small writes slower than
medium, the same in earlier runs: not explained. With MTP on, Qwen4's tracing costs about what it does with MTP off
(-30% at large against -28%). Before the fix, MTP on oQ4e
and oQ6e added 11-12% untraced (153, 138) but fell to 41 and 34 at large (97 and 90 with MTP off), and the untraced
run at its end was about 30% under its first. These are speeds from rest: under
sustained load the Mac slows itself, traced or not (Flash Next on ds4, untraced, fell from 69 to 42 tokens a second
over 2.5 minutes of back-to-back replies and was back after 90 s idle), so a long agent run writes slower than this.

The two things done on request, in seconds: one word of a 300-token reply changed (until the new word shows), and
the engram inspection of a reply after about 1,000, 4,000 and 16,000 tokens of conversation.

| | one word changed | engram inspection |
|---|---|---|
| Qwen3.5 2B, oMLX | 0.1 | |
| Qwen3.6 35B, oMLX | 0.6 | |
| Qwen3.8 27B (MTP), oMLX | 0.6 (a concept at one token: no Jacobian lens on it) | |
| Inkling 2 Mini (MTP), oMLX | 0.4 | |
| Qwen4 35B A3B (oQ8e, MTP off), oMLX | 1.1, one run, not explained (oQ4e and oQ6e 0.3) | |
| Flash Next, oMLX | 0.7 | 8, 29, then refused (oMLX's memory guard, at 107 GB) |
| Flash Next, ds4 | 0.8 | 2, 6, 25 |
| DeepSeek V4.1 Flash, ds4 | 14 (a concept at one token; the model is read from disk) | 41, 44, 120 (a token at a time) |
| Flash Next, llama.cpp | 0.6 | 4, 10, 46 |

Flash Next on llama.cpp at its full 262,144 context keeps 9 GB beside the model (5 GB at 131,072) and writes a
short reply as fast as at 32k. A longer conversation is read slower and written after slower: its engram
inspection took 4 min after 66,000 tokens, 8 after 122,000, 15 after 223,000 and 20 after 252,000, and the reply
after 252,000 was written at 26 tokens a second, traced, against 37 after 1,000
(`experiments/reports/llama-bench-context.md`).

## The jobs

The jobs, as run on a fresh install on that Mac: one concept learned with its calibration, and a
Jacobian lens fitted (llama: 2026-12-02, Flash Next on ggml-org's IQ4_NL). Flash Next under oMLX leaves little memory free; its jobs fit because a job's own requests are
not traced.

| | Qwen3.6 35B, oMLX | Qwen3.8 27B (MTP), oMLX | Flash Next, oMLX | Flash Next, ds4 | Qwen3.5 2B, llama | Qwen3.6 35B, llama | Flash Next, llama |
|---|---|---|---|---|---|---|---|
| `concept learn` with its calibration | 25 to 43 min | 33 to 68 min | under 25 min, then 51 min to calibrate | 1 h 18 min to 2 h 28 min | 2 min, then 18 to calibrate | 51 min: about 6, then 44 to calibrate\* | 19 min, then 35 to calibrate |
| `jlens learn`, 4 windows | 2 h 37 min | not run | not run | needs oMLX | needs oMLX | needs oMLX | needs oMLX |

\* `experiments/llama_step1/results35/learn.json`, run 2026-12-01 on the build before the patch was squashed: 50.8 min
in all. The split is an estimate (37 chat probes refused while it measured, about 10 s apart), not a measured phase
time.

## Jacobian lens fits

More windows stop helping: the held-out score of Flash Next's lens rose to 0.27 by its 12th window and was
0.28 at its 42nd; Inkling 2 Mini's was 0.41 at 8 windows and 0.44 at 16, the last four within 0.01 of each other.
