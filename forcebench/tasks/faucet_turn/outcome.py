"""Final outcome contract for faucet detent traversal and water flow."""

from forcebench.outcome import OutcomeCriterion, evaluate_criteria

CRITERIA = (
    OutcomeCriterion("detent_crossed", "detent_not_crossed", "The valve crossed the hidden detent."),
    OutcomeCriterion("within_final_angle_tolerance", "valve_outside_paper_window", "Final angle lies in [C, C + 2.1 degrees]."),
    OutcomeCriterion("water_visible", "water_not_flowing", "Water remains visibly on at submission."),
    OutcomeCriterion("gripper_released", "gripper_not_released", "Gripper opening is at least 65 percent."),
    OutcomeCriterion("tcp_lifted_clear", "tcp_not_lifted_clear", "TCP is at least 90 mm above the closed-angle grasp height."),
    OutcomeCriterion("valve_stationary", "valve_still_moving", "Absolute valve speed is at most 0.01 rad/s."),
)

def evaluate_report(report):
    return evaluate_criteria(report, CRITERIA)
