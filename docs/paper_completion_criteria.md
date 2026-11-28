# Paper completion criteria

Authority: [ForceBench, Appendix A](https://arxiv.org/html/2610.19604v1#A1),
arXiv:2610.19604v1. The public runtime uses these criteria for collection and
model evaluation. The 2026-11-28 correction fixes omitted completion gates.

| Task | Complete outcome |
|---|---|
| Weight Sort / CoM Sort | Correct placement, released and settled. |
| Faucet Turn | Crossed detent; final angle in [C, C+2.1°]; water on; opening ≥65%; TCP ≥90 mm above closed grasp; speed ≤0.01 rad/s in magnitude. |
| Faucet Direction | Crossed easy-direction detent; signed final angle ≥C, with no upper bound; same water, release, lift and speed checks. |
| Stove Turn | Crossed C+0.5°; final angle within 3° of it; flame on; opening ≥80%; TCP ≥30 mm above knob center. No speed gate. |
| Stove Press | Latched crossing of C+0.5° in the easy direction while pressed ≥7 mm. No terminal release, flame or angle gate. |
| Drawer Pull | Opening in [resistance onset, target+2.5 mm], stable for 15 frames, latch intact and opening ≥65%. Target resistance is 2.35 N. |
| Nut Thread | Center error ≤2.5 mm, signed height error [−2,+1] mm at target 32 mm above bolt root, unoriented tilt ≤10°, opening ≥65%, clearance ≥70 mm horizontally or ≥55 mm vertically. |

For Drawer Pull, the stability counter uses the same asymmetric interval as
the outcome judge and retains the existing speed threshold of 0.010 m/s.
The drawer collector now opens the gripper and records a post-release settling phase.
Missing stability/release measurements cannot establish success. Peak resistance
remains diagnostic; it does not add a second force threshold to the accepted interval.

The angle-only helpers describe mechanism predicates, not complete outcomes.
The evaluator calls `evaluate_final_state_for`, which reads measured gripper/TCP
state and combines all task conditions. Early termination captures a complete
success report; entering an angle interval alone does not end an episode.

`tests/test_paper_completion_runtime.py` executes the production runtime hooks
with measured-state fixtures without importing Isaac. It checks inclusive bounds,
one-condition failures, batched environment selection, the drawer stability
counter and Stove Press's distinct event semantics. These are CPU regression
checks, not a fresh 16,000-episode GPU reproduction. Historical paper tables and
previous validation receipts are unchanged and do not certify this revision.
