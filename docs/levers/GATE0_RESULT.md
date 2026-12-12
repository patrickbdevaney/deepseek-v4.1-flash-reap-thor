# Gate 0 (wave B1): the U384 oracle + A5 TempQuant

Generated 2026-12-09T16:18:42-0500 by ops/levers/gate0.py report from $W/gate0/report.json. Registered in docs/SPRINT_LOG.md before any data. U384r = U312 with the 72 pruned experts per layer back at D2 IQ1_M (same quantizer), torch layer-streamed replay; U312r = the same replay with U312's keep-set.

## Validity (replay U312r vs engine U312g, same rows)

| panel | U312r | engine | diff | tol | pass |
|---|---:|---:|---:|---:|---|
| validate | 0.7809 | 0.7824 | -0.0015 | 0.01 | True |
| coverage | 0.4845 | 0.4836 | +0.0009 | 0.01 | True |

Comparable: **True**

## Gap on the validate set

kl32 U312r 0.7809, U384r 0.7092; d(U384-U312) -0.0717 [-0.1569, -0.0043] (row-cluster 95%); top-1 0.7329 -> 0.7483

## Gap on the coverage set

kl32 U312r 0.4845, U384r 0.3687; d(U384-U312) -0.1158 [-0.1307, -0.1021] (row-cluster 95%); top-1 0.7714 -> 0.7983

## Coverage panel: per-subdomain gap (k312 - k384, positive = headroom)

Subdomain-mean gap D = +0.1162 [+0.1111, +0.1222] over 135 subdomains (U312r mean k 0.4839; relative 24.0%; gap > 0 in 135)

| family | subdomains | mean gap [95% CI] | mean k312 | rel |
|---|---:|---|---:|---:|
| essential_web | 67 | +0.0797 [+0.0739, +0.0863] | 0.4858 | 16.4% |
| fw2 | 36 | +0.0983 [+0.0920, +0.1054] | 0.5312 | 18.5% |
| github_code | 30 | +0.2149 [+0.1969, +0.2355] | 0.4329 | 49.6% |
| hdl | 2 | +0.1822 [+0.1201, +0.2452] | 0.3332 | 54.7% |
| PRE-NAMED Rust/Verilog/VHDL | 3 | +0.2017 [+0.1401, +0.2651] | 0.3641 | 55.4% |

| subdomain | family | k312 | gap [95% CI] | m |
|---|---|---:|---|---:|
| code:CSS | github_code | 0.6327 | +0.5106 [+0.4171, +0.6247] | 0.3819 |
| code:Haskell | github_code | 0.6963 | +0.4443 [+0.3461, +0.5060] | 0.241 |
| code:Visual Basic | github_code | 0.7218 | +0.3968 [+0.2449, +0.5049] | 0.2562 |
| code:Assembly | github_code | 0.5899 | +0.3256 [+0.2585, +0.3787] | 0.2352 |
| lang:ell_Grek | fw2 | 0.6638 | +0.3241 [+0.1994, +0.4642] | 0.0974 |
| code:GO | github_code | 0.4948 | +0.3209 [+0.1957, +0.4879] | 0.2175 |
| code:Scala | github_code | 0.5981 | +0.3195 [+0.1665, +0.4570] | 0.2153 |
| lang:kat_Geor | fw2 | 0.6844 | +0.3125 [+0.2866, +0.3384] | 0.0719 |
| fdc:58 | essential_web | 0.7982 | +0.2810 [+0.1061, +0.5171] | 0.0902 |
| code:HTML | github_code | 0.3721 | +0.2665 [+0.0864, +0.4333] | 0.286 |
| code:C# | github_code | 0.4483 | +0.2544 [+0.1279, +0.3824] | 0.2462 |
| code:Julia | github_code | 0.4974 | +0.2509 [+0.2140, +0.2979] | 0.185 |
| lang:mya_Mymr | fw2 | 0.6103 | +0.2420 [+0.2108, +0.2643] | 0.0664 |
| code:Rust | github_code | 0.4257 | +0.2408 [+0.1097, +0.3696] | 0.191 |
| lang:cmn_Hani | fw2 | 0.8372 | +0.2359 [+0.1362, +0.3233] | 0.1418 |
| code:Rust (pre-named) | github_code | 0.4257 | +0.2408 [+0.1097, +0.3696] | 0.191 |
| hdl:Verilog (pre-named) | hdl | 0.3498 | +0.1752 [+0.0814, +0.2775] | 0.1601 |
| hdl:VHDL (pre-named) | hdl | 0.3166 | +0.1892 [+0.1215, +0.2634] | 0.2496 |

Correlation gap vs m (dropped routing mass): Pearson 0.790, Spearman 0.803 (n 135)

**Decision (registered):** {"primary": {"rule": "D >= 0.0172 and CI lo > 0", "pass": true}, "secondary": {"rule": "family mean gap >= 0.05 and CI lo > 0", "prenamed_pooled": true, "multilingual_fw2": true}, "build_wave_c": true, "scope": "general (all subdomains)"}

## A5 TempQuant

T* = 1.04 (train: coverage rows, k33 0.4694 -> 0.4671); held-out 12 rows k33 0.7673 -> 0.7495, d -0.01779 [-0.02717, -0.00898]; kl32 d -0.01527 [-0.02473, -0.00622]. (Labels corrected by hand 2026-12-09: the generator printed k33 as kl32.) Ships as a sampling default: **True**. Top-p: not fit: KL(teacher || student) is +inf whenever top-p truncation removes a teacher top-32 id; top-p is a sampling-safety setting, not a calibration of the distribution.

