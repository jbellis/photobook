# Cloud Run Option Summary

## Why Cloud Run fits your constraints
- Lowest operations friction among managed compute choices: no Kubernetes, no custom cluster, no VM patching.
- Works for bursty/replayed work (e.g., once/day) because jobs are event/CLI-triggered.
- Good match for a reflow-only workload if it can run in a self-contained container.

## Important limitation you already hit
- Cloud Run jobs currently cap **CPU at 8 vCPUs per instance**. A single 32-core instance is not possible directly in Cloud Run.
- For reflow parallelism, that means either:
  - run fewer/larger chunks on one 8-vCPU job, or
  - fan out to multiple jobs/tasks.

## Cost estimate (for reference)
Current Cloud Run pricing is usage-based (vCPU + memory + requests overhead) with region-specific rates. Approx formula:

`cost = vCPU × seconds × vCPU_price + memoryGiB × seconds × memory_price`

In many regions this is roughly:
- CPU: `$0.000018` per vCPU-second
- Memory: `$0.000002` per GiB-second

So a 10-minute (600s) job at 8 vCPU / 32 GiB is ~`$0.0864 + $0.0384 = $0.1248`.

Implication:
- Single 8-vCPU job for 10m: about `$0.12` raw compute.
- If you parallelize into 4 workers (roughly equivalent to 32-core throughput), budget ~`$0.5` max at equivalent total core-seconds (plus memory + scheduling variance).

## Startup vs runtime
- A cold pull/start can be noticeable for small runtimes because image pull and container init can be seconds to low minutes.
- With reflow jobs near `~10m`, if startup is long enough it can materially affect effective cost/utilization.
- Use a `small`, dependency-bounded image (already done for reflow-only path) and avoid rendering-only dependencies to reduce startup.

## Caching behavior
- Artifact Registry stores your image, so container layers are reused once pulled in a region/zone.
- First run in fresh pool may pull layers; repeated runs are usually faster due to cache hits.
- There is no guaranteed near-instant warm cache for arbitrary day-to-day one-off jobs; treat warm start as an optimization, not a contract.

## Spot-like / “patient” pricing on Cloud Run
- Cloud Run does not expose an AWS-Spot style preemptible SKU in the same model.
- If you need explicit interruption-pricing tiers, you should move the orchestration to compute that supports spot/preemptible VMs (Cloud Batch + Spot VMs, AWS Batch/EC2 Spot, Azure Spot, etc.).

## How to run without cloud-native coordinator
- You can trigger jobs from your local workstation via `gcloud run jobs execute ...` (or equivalent CLI/API) without hosting your own coordinator in GCP.
- Keep coordinator logic external: local scripts split pages/chunks, then fire one job per chunk.

## Recommendation for your case
- If you want **lowest ops friction** and no k8s/admin:
  - Keep Docker + Cloud Run Jobs.
  - Split book into page-groups per job (not max parallelism) to amortize startup.
  - Keep render dependencies out of this image.
- If sustained cost is the only concern and you can tolerate retries, test a preemptible/spot VM batch path only after Cloud Run proves throughput/shape.
