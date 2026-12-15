# Operating a canary experiment

Start A and B on the same baseline. Warm both in parallel, calibrate single-replica capacity and collect fresh A/A evidence before comparing an optimization. A baseline mismatch triggers additional warm-up and investigation while baseline traffic continues; it is not an optimization win.

The research agent explores on CPU and allocates one matching GPU for bounded experiments. Qualified candidates remain frozen while later research continues. Inspect the exact change, measured evidence and limitations before approving or rejecting it in the UI. Rejection discards that candidate. Approval allows preparation and shadow validation before gradual cohort exposure.

Each measured phase has at least three minutes of warm-up. Warm-up samples do not enter gates. Required sample counts, latency/reliability guards and the uncertainty interval determine expansion. Shared input-context rejections remain in raw counts but cannot count as valid performance pairs; candidate-only and unknown failures remain failures.

During candidate loading one healthy serving GPU handles inputs at the validated rate. After successful full exposure the other replica is replaced. A completed deployment becomes the next baseline and starts another round; research continues. Pause/resume and return-to-baseline controls remain available.

Inspect retained request, gate, benchmark and job records for failures. Official grading distinguishes task success from agent exit status. Check worker health and loaded release identity during recovery, and preserve full warm-up before marking a recovered replica ready. Stop only confirmed scheduler identities or use the Kubernetes ownership receipt cleanup command.
