#!/usr/bin/env bash
# Chain line for the coverage-v2 teacher resume after the cov_2a VOID (2026-12-09): v2_teacher.sh's own path is already
# in done.txt, so the chain would skip it. Same registered driver, same cap.
exec bash /home/patrickd/deepseek-v4.1-flash-reap-thor/ops/coverage/v2_teacher.sh
