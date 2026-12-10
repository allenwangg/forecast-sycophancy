Round I: first attempt died silently during probe texts at batch 16 (memory: 3B in fp32 is ~12 GB of 15). Restarted ~23:13 UTC with batch size 4 for hidden-state reads; t1 answers reused from checkpoint. Batch size does not change the computation beyond padding.
Restart 2 (~23:38 UTC): the cloud environment restarted mid-run; resumed from saved contexts N and PA.
