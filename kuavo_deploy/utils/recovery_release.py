"""Explicit pre-Recovery hand release using measured feedback, no arm commands."""


def open_before_recovery(config, read, send_open, check, wait, clock, emit, skill, hand_indices=(7,15)):
    if not config.get('enabled',False):return False
    right_only=tuple(hand_indices)==(15,)
    if not right_only and tuple(hand_indices)!=(7,15):raise ValueError('Release supports right hand or both hands')
    stamp,state=read()
    if all(abs(state[i])<=config['open_threshold'] for i in hand_indices):
        return False
    origin=state[:7]+state[8:15]
    deadline=clock()+config['timeout'];stable=None;previous=None
    emit('state',state='OPENING_RIGHT_HAND_BEFORE_RECOVERY' if right_only else 'OPENING_HANDS_BEFORE_RECOVERY',requested_skill=skill)
    while True:
        check()
        stamp,state=read()
        if previous is not None and stamp<previous:raise RuntimeError('Hand release feedback clock reversed')
        previous=stamp
        q=state[:7]+state[8:15]
        if max(abs(a-b) for a,b in zip(q,origin))>config['arm_drift_tolerance']:
            raise RuntimeError('Arm drift during pre-Recovery hand release')
        is_open=all(abs(state[i])<=config['open_threshold'] for i in hand_indices)
        stable=(stamp if stable is None else stable) if is_open else None
        if stable is not None and stamp-stable>=config['stable_seconds']:
            emit('state',state='RIGHT_HAND_OPEN_BEFORE_RECOVERY' if right_only else 'HANDS_OPEN_BEFORE_RECOVERY',requested_skill=skill,
                 feedback=[state[7],state[15]])
            return True
        if clock()>=deadline:raise TimeoutError('Hands did not open before Recovery')
        send_open()  # Hand-only command, never generates a new arm action.
        wait(.05)
