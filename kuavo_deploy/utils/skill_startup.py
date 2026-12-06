"""Sequential checkpoint startup using metadata readiness only; no model/ROS imports."""


def start_sequential(skills, start, ready, check, stop, clock, timeout, emit):
    for skill in skills:
        if stop.is_set():
            return False
        deadline = clock() + timeout
        emit('server_loading', skill=skill)
        start(skill)
        while not stop.is_set():
            check()
            if ready(skill):
                emit('server_ready', skill=skill)
                break
            if clock() > deadline:
                raise TimeoutError(f'{skill} checkpoint startup timed out after {timeout}s')
            stop.wait(.2)
        if stop.is_set():
            return False
    return True
