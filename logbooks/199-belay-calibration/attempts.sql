SELECT "cluster", job_id,task_id,attempt_id,state,started_at,finished_at,exit_code FROM "iris.controller_db__task_attempts"
WHERE ts >= TIMESTAMP '2026-12-29 05:43:00'
  AND ts < TIMESTAMP '2026-12-31 05:43:00'
  AND job_id LIKE '/dlwh/bc199-%'
  AND "cluster"='cw-us-east-08a'
ORDER BY started_at LIMIT 200
