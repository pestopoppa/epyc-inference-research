Use a 32-lane Q8_0 set-rows kernel for up to 6144 quantization blocks on gfx90a. Larger inputs keep the existing kernel because MI210 measurements show a crossover.

MI210 (104 CUs), 78 shapes, bit-exact ABBA measurements; delta is W32 relative to W64:

| Q8_0 blocks | W32 delta range | Outcome |
| --- | ---: | --- |
| 8-6144 | -60.23% to -1.99% | W32 faster on all measured shapes |
| 8192-32768 | +0.68% to +117.11% | W32 slower on all measured shapes |

The ranges include the recorded -60.23% and +117.11% outliers. No measurements are reported between 6144 and 8192 blocks; the gate conservatively uses 6144.

AI usage disclosure: Codex assisted with the patch and this description.

_Written with Codex_
