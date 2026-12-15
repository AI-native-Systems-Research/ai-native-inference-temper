# Verification scope

The automated suite covers LSF rendering, Kubernetes GPU ownership and UID cleanup, independent serving RPCs, stale-release recovery, loading locks, warm-up separation, raw failure preservation, recorded replay eligibility, official native grading, exact-candidate approval, continuing rounds and request pacing.

The simulator records host-scheduling interruptions and resumes paced synthetic arrivals without catch-up bursts. Live load-generator scheduling violations still stop validation; request failures and in-flight caps remain guarded in both modes.

Public CI uses public dependencies and excludes optional recording-provider tests. Run those tests separately with your compatible provider. Local simulator tests establish control flow and continuing service, not GPU performance. Hardware tests require operator-supplied infrastructure and matching devices.

A limited live experiment used three matching H100 80GB devices. A/A completed 48 successful requests per replica with p95 TPOT 39.56 and 40.38 ms (2.1% difference). A recorded 19-request candidate comparison removing only eager execution measured E2E TPS 22.95 to 131.62 (+473.6%) and an independent reversed-order comparison 22.93 to 130.01 (+467.0%). Both preserved four simple smoke checks and recorded zero request errors. These are limited development measurements, not proof of production promotion, benchmark solve-rate improvement, or peak server capacity.

Fresh native task Pods verified the prepared Python environment and tool execution. Separate official grading and isolated serving-replica recovery were exercised. Run-specific resource identities, endpoints, credential details, screenshots and private paths are intentionally absent from this document.
