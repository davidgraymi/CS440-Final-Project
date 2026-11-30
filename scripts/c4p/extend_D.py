"""Continue long-D (main seed 0) from 22k to 44k updates, in a new run folder so the 22k
checkpoint stays as it is. runs/c4p-long-D-44k starts as a copy of runs/c4p-long-D
(ckpt.pt, log.jsonl) and resumes with --steps 44000. The cosine schedule is a function of
--steps, so the learning rate jumps from its 22k floor (0.1x peak) to ~0.56x peak at the
resume and anneals again to 0.1x at 44k: a warm restart.
State in runs/queue/c4p-ext-state.json. Run from the repo root.

History (2026-11-25/26): queued as below, then a power outage stopped the mini at update 27,800.
The run resumed from its 27,000 checkpoint outside Ray, with the same job command under
scripts/guarded_run.sh (C4_GUARD_DNS=1); log lines 27,100-27,800 from before the outage were
dropped so the log has no repeats. Results: results/c4p/c4p-long-D-44k/."""
import argparse
import time
from cs440_final_project.outer_loop import Driver, PILOTS, log

NAME, STEPS = "c4p-long-D-44k", 44000


class CarryRunDriver(Driver):
    def submit(self, name, cmd):  # the Mac that runs it also needs the checkpoint to resume from
        spec = self.jq.make_spec(cmd, name=name, collect=[f"results/c4p/{name}", f"runs/{name}"])
        jid = self.jq.ray.get(self.queue.submit.remote(spec))
        st = self.state.setdefault(name, {"tries": 0})
        st.update(id=jid, tries=st["tries"] + 1, submitted=time.strftime("%F %T"), retry_at=None)
        self.save()
        log(f"{name}: queued as {jid} (try {st['tries']})")


args = argparse.Namespace(prefix="c4p-ext", max_tries=50, retry_wait=300, poll=60,
                          eval_every=1000, eval_limit=0, force_winner=None)
d = CarryRunDriver(args)
both = [("tactical", 1000), ("general", 200)]
jobs = [(NAME, d.job_cmd(NAME, STEPS, f"{PILOTS['D']} --seed 0", both), both)]
log(f"=== extend long-D: {NAME}, resume 22000 -> {STEPS} ===")
d.run_batch(jobs)
log("=== extend long-D: done ===")
