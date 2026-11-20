"""P0-3: call-back latency proxy. Live Sonnet (pre-approved 11-20), one request at a time, no cache.
Prompt = today's SYSTEM + box_bookcase USER prompt (prompts_now.txt) + a call-back-shaped tail (state + evidence), text only."""
import json, sys, time
from world_model.v2.nero.pan import llm
src = open(sys.argv[1]).read()
sysp = src.split("=== SYSTEM ===")[1].split("=== USER (box_bookcase) ===")[0].strip()
user = src.split("=== USER (box_bookcase) ===")[1].split("=== GEO FIRST")[0].strip()
tail = ("\n\nRUN-TIME CALL-BACK. The robot is executing the plan above. It has finished step 1 (lift) and is at rest at the boundary before step 2. "
        "New reading: claw load implies payload mass 4.1 kg (prior box 1.0-3.0 kg). The certified recovery for step 3 no longer covers this mass "
        "(checker: torque row margin -6.2 Nm at joint 2 for the fallback 'retrace'). The robot will set the object down on the start counter before step 3. "
        "Return a complete new plan from rest, in the same reply format.")
be = llm.ClaudeCodeVLM("claude-sonnet-5-5", "high")
n = int(sys.argv[3]); out = open(sys.argv[2], "a")
for k in range(n):
    t0 = time.time()
    try:
        r = be.ask(user + tail, system=sysp, max_new_tokens=4096)
        row = dict(k=k, ok=True, wall_s=round(time.time()-t0, 2), meta=be.last, chars_in=len(sysp)+len(user)+len(tail), chars_out=len(r["texts"][0]))
    except Exception as e:
        row = dict(k=k, ok=False, wall_s=round(time.time()-t0, 2), err=str(e)[:300])
    out.write(json.dumps(row, default=str) + "\n"); out.flush(); print(row["k"], row["ok"], row["wall_s"], flush=True)
