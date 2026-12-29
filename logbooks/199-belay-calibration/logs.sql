SELECT "cluster", "key", seq, epoch_ms, data FROM "log"
WHERE "cluster"='cw-us-east-08a'
  AND epoch_ms >= 1798522980000
  AND epoch_ms < 1798695780000
  AND "key" LIKE '/dlwh/bc199-%'
  AND data LIKE '%BELAY199 %'
ORDER BY "key", seq LIMIT 10000
