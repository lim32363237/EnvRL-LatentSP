from agent_system.multi_turn_rollout import TrajectoryCollector


class SpidTrajectoryCollector(TrajectoryCollector):
    def preprocess_single_sample(self, item, gen_batch, obs):
        row_dict = super().preprocess_single_sample(item, gen_batch, obs)

        # Add 'admissibles' and 'history' to row_dict if present in obs
        if "admissibles" in obs:
            row_dict["admissibles"] = obs["admissibles"][item]
        if "history" in obs:
            row_dict["history"] = obs["history"][item]

        return row_dict

    @staticmethod
    def record_transition(row, next_obs, info, index, step, done):
        # The ALFWorld worker does not auto-reset. Never borrow the next row.
        anchor = next_obs.get("anchor")
        value = anchor[index] if anchor is not None else ""
        if done:
            value = info.get("final_observation", info.get("terminal_observation", value))
        row["next_obs"] = value if isinstance(value, str) else ""
        row["executed_action"] = info.get("executed_action", "")
        row["step_id"] = int(step)
        row["terminal"] = bool(done)
        if "training_record" in info:
            row["training_record"] = info.pop("training_record")
