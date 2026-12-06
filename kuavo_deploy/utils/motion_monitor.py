"""Pause interrupted trajectories on stale vision and re-plan from measured feedback."""


class VisionExpired(RuntimeError):
    pass


def move_with_fresh_vision(move, fresh, check, read, stop, clock, timeout, emit, context, open_threshold=.15, healthy=None, gripper_check=None):
    healthy = healthy or fresh

    def checked():
        check()
        if not healthy():
            raise VisionExpired()

    while True:
        try:
            move(checked)  # Every retry constructs a new trajectory from real measured joints.
            return
        except VisionExpired:
            deadline = clock() + timeout
            emit('motion_waiting_for_vlm', context=context, timeout_seconds=timeout)
            while True:
                check()  # Cancellation, process health and overall Demo deadline remain active.
                _, state = read()  # Fresh measured feedback is mandatory even while waiting.
                if gripper_check is not None:gripper_check(state)
                elif any(abs(state[i]) > open_threshold for i in (7,15)):
                    raise RuntimeError('Hands closed while waiting for VLM during motion')
                if fresh():
                    emit('motion_replanning_after_vlm', context=context)
                    break
                if clock() >= deadline:
                    raise TimeoutError(f'No fresh VLM result during {context} within {timeout}s')
                stop.wait(.05)  # No trajectory commands are submitted while vision is expired.
