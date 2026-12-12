#!/usr/bin/env bash
# Chain line resuming gptq_iq1m_full.sh at L36 (12-11 tick 260): the Seagate stash was stopped on purpose (~2 MB/s beside
# the Ergo download) after NVMe space was freed instead. The original line is keyed in done.txt, hence this path.
exec bash /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/levers/gptq_iq1m_full.sh
