# RISE Short camera fault results

[Study](../../docs/ROBUSTNESS.md) · [All 132 trials](results.json) · [Each interruption](events.csv) · [Interactive viewer](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/Dreamer-Corsa.html) · [Run the drivers](../../scripts/robust10/README.md)

**The simple fallback finished more often.** We scored every scheduled trial once. The 120 fault runs produced 66 valid laps and 54 failures. All 12 clean controls finished. The car used the LC26 on the familiar RISE Short circuit. Every driving command came from the tested driver.

## Matched outcomes

Each row compares Memory repair with one other response on the same 30 combinations of driving policy and schedule. Only the first four numeric columns count finishes. The remaining columns use pairs in which both drivers finished. A negative time difference means Memory repair was faster. Equal times count toward neither speed column.

| Compared with | Both | Memory only | Other only | Neither | Memory faster | Other faster | Median Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 8 | 9 | 2 | 11 | 4 | 4 | +9.0 ms |
| Simple fallback | 17 | 0 | 5 | 8 | 13 | 4 | -98.0 ms |
| Basic repair | 16 | 1 | 1 | 12 | 8 | 8 | +19.0 ms |

## Finishes and failures

A fit is a driving policy trained from a different initialization. The same two repair networks serve all three fits. Distance is the mean percentage of the 5,340 m timed lap completed across **all** 30 fault drives. It excludes the 200 m approach.

| Driver | Fit 367 | Fit 368 | Fit 369 | Collision | Invalid lap complete | Lap complete | Off track | Mean timed distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 4/10 | 3/10 | 3/10 | 0 | 0 | 10 | 20 | 60.30% |
| Simple fallback | 8/10 | 7/10 | 7/10 | 0 | 0 | 22 | 8 | 94.08% |
| Basic repair | 6/10 | 5/10 | 6/10 | 5 | 0 | 17 | 8 | 72.27% |
| Memory repair | 5/10 | 6/10 | 6/10 | 2 | 1 | 17 | 10 | 69.16% |

Each cell below counts the three fits that finished. The [plan](plan.json) gives the order and start of each interruption. Durations describe individual interruptions. A driver that leaves the track early can miss later events.

| Case | Duration | Original | Simple fallback | Basic repair | Memory repair |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Clean | 3/3 | 3/3 | 3/3 | 3/3 |
| 1 | 80 ms | 1/3 | 3/3 | 3/3 | 3/3 |
| 2 | 80 ms | 3/3 | 3/3 | 3/3 | 3/3 |
| 3 | 160 ms | 0/3 | 3/3 | 3/3 | 3/3 |
| 4 | 160 ms | 3/3 | 3/3 | 3/3 | 3/3 |
| 5 | 320 ms | 0/3 | 3/3 | 3/3 | 3/3 |
| 6 | 320 ms | 0/3 | 1/3 | 0/3 | 1/3 |
| 7 | 640 ms | 0/3 | 2/3 | 0/3 | 0/3 |
| 8 | 640 ms | 3/3 | 3/3 | 2/3 | 1/3 |
| 9 | 1280 ms | 0/3 | 1/3 | 0/3 | 0/3 |
| 10 | 1280 ms | 0/3 | 0/3 | 0/3 | 0/3 |

## Lap times

The game clock starts at the line. The clean comparison pairs each driver with Original for the same fit. The last column takes each valid fault lap’s percentage change from that driver’s clean lap for the same fit, then reports the median. The set of successful trials can differ between drivers.

| Driver | Clean median | Clean vs Original | Valid fault laps | Median valid lap | Paired vs clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1:48.528 | 0.00% | 10 | 1:48.692 | +0.03% |
| Simple fallback | 1:48.528 | 0.00% | 22 | 1:48.818 | +0.23% |
| Basic repair | 1:48.570 | 0.00% | 17 | 1:48.586 | 0.00% |
| Memory repair | 1:48.606 | 0.00% | 17 | 1:48.618 | +0.03% |

## Camera and controls

Across 291,643 commands, the detector raised alerts on **4,088 of 4,088 damaged frames**. It also raised **0 alerts on 287,555 frames without injected damage**. This result covers only the four scripted fault types and their appearance in this game.

[events.csv](events.csv) contains 402 interruptions reached by the drivers. The first decision is zero. A window starting at decision 100 for four steps includes commands 100–103 and ends at state 104. Speed is in km/h. Throttle and brake are separate averages across all applied commands in the window, including zeros. A partial window ends at the final recorded state.

For the first event, the SHA-256 digest includes game states through entry and every earlier command. It excludes the first response. In **18 of 30** groups the four histories matched exactly. This checks the recorded approach, including simulation time and motion. It cannot prove pixel identity. After the first alert, controls and trajectories can differ.

### Did the cars take the same approach?

The protocol matched each pair by driving policy and schedule. The recorded states and earlier commands were identical up to the first interruption in 19 of 30 Memory repair and Simple fallback pairs. In the other 11, at least one earlier command differed. We have no recording of the original rendered pixels to identify the cause. Even with clean images, times for fit 368 varied by 320 ms between responses.

We added a check after scoring. On those **19 identical approaches**, Simple fallback finished **13** and Memory repair finished **9**. Of nine common finishes, Memory repair was quicker in six with a median advantage of 76 ms. The full 30 pairs remain the primary comparison. The [event checker](../../scripts/robust10/events.py) recomputes this subset using the first-event hashes.

## Evidence and checks

- The [protocol](plan.json), [source and weight identifiers](freeze.json) and [training record](training.json) fix the test conditions. The short names in the files are `original`, `fallback`, `robust` for Basic repair and `memory` for Memory repair.
- The [live file](results.json) lists game verdicts, timed distance, timing sectors on valid laps, detected frames, source hashes and trace hashes. We independently checked all compressed traces against the summaries, including the final step where the car receives no command.
- The [recorded test](replay.json) contains window counts for the same 2,510 decisions, three fits, four responses and two image conditions. The column names appear at the top. Blackouts cover 39 groups of eight decisions. The rest of the recording is in `other`.
- The [illustration](film.json) identifies the source runs and the replay checks. The simulator tests were unfilmed. The comparison clip uses saved motion. Its engine sound comes from a reconstruction.
- Run `make check` for public checks, including totals, matching, window coverage, bounds and source identities. The original game traces, training recordings and per-step replay commands stay private. A hash lets someone who has the file verify it. It cannot replace the file.

## Compute

WATcloud ran Slurm array `816448` on 23 December 2026. Eleven workers shared two RTX 3090 GPUs for Chrome rendering. JAX ran the driver on CPU. Each worker reserved 3 GiB of GPU memory, three CPUs and 8 GiB of RAM. The largest sampled Chrome GPU footprint was 631 MiB across 4,570 samples. Sampling every five seconds can miss peaks.

The array took 51 minutes and 8 seconds. All workers completed with no retries. We checked 291,643 commands, 5,832,860 physics ticks and 396 transferred files against their remote hashes. A separate tally from the original summaries reproduced all scores. The three pilots and local demonstrations do not count toward the 132 runs.

[WATcloud setup and worker code](../../scripts/robust10/cluster/README.md) · [Evidence rules](../../docs/EVIDENCE.md)
