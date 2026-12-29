# admission-policies

Admission policies for the job scheduler of a GPU cluster. For each new job, a policy keeps its size, changes it or holds the job back. The goal is a fair queue.

The package uses only the Python standard library (3.13 or later). Kavier runs it in its cluster simulator. It does not import Kavier, so another scheduler can use it too.

The `kavier cluster` section of the Kavier README describes each policy.

## Usage

The scheduler creates one policy and calls `admit` for each new job. `admit` returns the GPU count and the duration to use.

```python
from admission_policies import JainFairThrResize
from admission_policies.recommender import RecommendationClient

# With "fallback", a job keeps its size when the service fails. The default stops with an error.
client = RecommendationClient("http://127.0.0.1:8080", on_error="fallback")
job_specs = {}  # the scheduler adds each job here before it calls admit

policy = JainFairThrResize(
    cluster_capacity_gpus=64,
    node_capacities=[8] * 8,
    recommend=client.predict_duration,  # the policy finds the client from this method
    job_specs=job_specs,
    simulation=False,
)

job_specs[7] = {
    "job_id": "job-7",
    "gpus": 16,
    "nodes": 2,
    "vc": "research",
    "metadata": {
        "metadata.model_name": "granite-3.1-8b-instruct",
        "metadata.method": "full",
        "metadata.tokens_per_sample": "2048",
        "metadata.batch_size": "8",
    },
}
gpus, _ = policy.admit(
    now=120.0,
    idx=7,
    gpus=16,
    duration_s=None,  # unknown
    pending=[(4, 30.0), (4, 45.0)],  # (GPUs, submit time) of each queued job
    running=[32, 16],  # GPUs of each running job
    feasible=lambda size: size <= 64,  # whether a size can ever start
)
```

When a job ends, call `policy.job_finished(duration_s)` with the time it ran. `alpha-fair-thr-resize` uses the mean of these durations to predict whether another job arrives soon. The other policies ignore the call. Then call `policy.forget_job(idx)` and remove the job from `job_specs`, or the memory keeps growing.

With one queue per virtual cluster (VC), call `policy.for_queue(vc)` once per VC and use the returned policy for its jobs.

## HTTP server

The server is optional. It is for a scheduler that cannot import the package, for example one that is not written in Python. It also uses only the standard library.

**1. Start the server** - give it the size of the cluster and a default policy. In this repository, run it from the Kavier folder with `uv run` in front.

```bash
python -m admission_policies.server --policy jain-fair-thr-resize --num-nodes 16 --node-gpus 8
```

It listens on `http://127.0.0.1:8766`. Check that it runs:

```bash
curl http://127.0.0.1:8766/health
# {"status": "ok"}
```

**2. Ask for the size of each new job** - send the job with the queued and running jobs. Times are in seconds, all on the same clock.

```bash
curl http://127.0.0.1:8766/jobs/admit -H "Content-Type: application/json" -d '{
  "now_s": 120,
  "job": {"job_id": "job-7", "gpus": 16, "nodes": 2, "vc": "research",
          "training": {"model_name": "granite-3.1-8b-instruct", "method": "full",
                       "tokens_per_sample": 2048, "batch_size": 8}},
  "pending": [{"job_id": "job-5", "gpus": 4, "submit_s": 30}],
  "running": [{"job_id": "job-1", "gpus": 32}]
}'
# {"job_id": "job-7", "gpus": 4, "nodes": 2, "resized": true, "reason": "resized"}
```

To choose the policy of one job, add it to the request, for example `"policy": "jain-fair-thr-resize-count-penalty"`. It replaces the `--policy` of the server. Without `--policy`, every request must name one.

A resized job keeps the nodes it asked for, and gets more only if its GPUs do not fit. Add `"resize_nodes": true` to the request to give it the fewest nodes that fit instead. In the example above, the 4 GPUs then go on 1 node, not 2.

**3. Start the job** - use the `gpus` and `nodes` of the answer. When the size did not change, `reason` tells why.

**4. Report each job that ends** - `duration_s` is the time it ran. Send `null` for a job that never started.

```bash
curl http://127.0.0.1:8766/jobs/finished -H "Content-Type: application/json" -d '{"job_id": "job-7", "duration_s": 5400}'
# {"job_id": "job-7", "known": true}
```

For a client in Go, see [`examples/alpha_fair_client.go`](examples/alpha_fair_client.go). It uses `alpha-fair-thr-resize`.

### Recommendation service

`jain-fair-oom-resize`, `jain-fair-oom-resize-count-penalty` and `alpha-fair-thr-resize` need a recommendation service. For the other policies it is optional. Add its URL:

```bash
python -m admission_policies.server --policy jain-fair-oom-resize --num-nodes 16 --node-gpus 8 --recommender-url http://127.0.0.1:8765
```

At startup, the server retries for up to 120 seconds until the service answers, so either one can start first. Change the limit with `--recommender-wait-s` (`0` for no retry, `inf` for no limit).

If the service fails later, new jobs keep their size. The server uses the service again as soon as it is back.

### Notes

- **Options** - `--help` lists them all. Use `--node-capacities 2x3,8x2` for nodes of different sizes, and `--vc-queues` for one queue per VC.
- **Several policies** - every policy learns from all the jobs, so a request can switch policy at any time. A job is sized once, so sending it again with another policy gives the first answer until the job is reported as finished.
- **Log** - it shows the status, job, GPUs and nodes of each answer. Add `-v` to also log each request when it arrives.
- **VC quotas** - when VCs have quotas, send the quota of the job's VC as `max_gpus` in each `/jobs/admit` request. Without it, the limit is the whole cluster. With `--vc-queues`, `alpha-fair-thr-resize` then counts too many free GPUs.
- **Fields** - the docstring of [`server.py`](src/admission_policies/server.py) describes every field of the requests and answers.
- **Finished jobs** - report every admitted job, or the memory keeps growing.
- **Restart** - the state is only in memory. After a restart, the policy learns the largest requests and the mean duration again.
- **Access** - there is no authentication. The server listens on localhost by default. Do not expose it.
- **Hold policy** - `jain-fair-hold` is not served.

## Simulation and real scheduler

| | `simulation=True` (default) | `simulation=False` |
|---|---|---|
| Largest candidate size | Largest request of the VC in the whole trace | Largest request of the VC seen so far, the new job included |
| Duration of a resized job | Estimated by the recommendation service | Never asked. A given `duration_s` is rescaled linearly, and `None` stays `None` |
| `job_specs` | The whole trace, given at the start | Filled by the scheduler as jobs arrive |

`alpha-fair-thr-resize` uses only the durations of finished jobs in both cases. Before any job finishes, it assumes that another job arrives soon.

## Tests

Run `uv run pytest packages/admission-policies` from the Kavier folder.
