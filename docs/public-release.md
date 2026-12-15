# Preparing a public release

Use the sanitized source export, not the private development Git history. The export tool copies only source-controlled or new source files, rejects symlinks/unreviewed binary assets, address literals, credential patterns and operator-configured private patterns, and writes file hashes. Generated run directories, credentials, build output, dependency checkouts and Git metadata are excluded.

Provide private deny patterns in an external JSON list of regular expressions. Keep that policy outside the repository. Scan findings identify a file/rule category without printing secret values. Re-run the scan after edits and inspect the export before publication.

Projects, SSH hosts, storage paths, GPU selectors, model snapshots, provider credentials and note destinations are runtime configuration. LSF and OpenShift are generic supported backends. A different scheduler requires its own adapter; changing a label does not change scheduling semantics.

Create fresh Git history in the reviewed export and configure the intended public destination explicitly. Do not copy old Git objects, private screenshots, logs, generated manifests, receipts, authentication files, model weights or captured traffic into the public repository. Choose the release license and public author identity deliberately before publishing.
