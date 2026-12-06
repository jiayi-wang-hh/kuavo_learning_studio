"""Synchronous 14-joint interpolation; shared phase, limits and measured arrival."""
from .recovery_entry import joints, smooth_plan, smooth_point


def move_both(target, config, read, send, check, wait, clock, emit, lower, upper, previous_command=None, gripper_check=None):
    target=joints(target,14)
    _,state=read()
    actual=joints(state[:7]+state[8:15],14)
    start=joints(previous_command,14) if previous_command is not None else actual
    if max(abs(a-b) for a,b in zip(start,actual))>config['motion'].get('left_hold_tolerance',.1):
        raise RuntimeError('Paired entry tracking error exceeds hold tolerance')
    if any(not lo<=q<=hi for q,lo,hi in zip(start,lower,upper)):
        raise RuntimeError('Paired start outside joint limits')
    if any(not lo<=q<=hi for q,lo,hi in zip(target,lower,upper)):
        raise RuntimeError('Paired target outside joint limits')
    if max(abs(a-b) for a,b in zip(start,target))>config['max_transition_delta']:
        raise RuntimeError('Paired transition exceeds displacement bound')
    m=config['motion']
    plans=[smooth_plan(start[k:k+7],target[k:k+7],m['duration'],m['rate_hz'],m['max_velocity'],m['max_acceleration']) for k in (0,7)]
    count=max(p[2] for p in plans);duration=count/m['rate_hz']
    emit('paired_motion_started',start=start,target=target,duration_seconds=duration,steps=count)
    def feedback():
        check()
        stamp,s=read()
        if gripper_check is not None:gripper_check(s)
        elif any(abs(s[i])>config['open_threshold'] for i in (7,15)):
            raise RuntimeError('Paired motion requires both hands open')
        q=joints(s[:7]+s[8:15],14)
        if any(not lo<=x<=hi for x,lo,hi in zip(q,lower,upper)):
            raise RuntimeError('Paired measured arm outside limits')
        return stamp,q
    period=1/m['rate_hz']
    previous_send=None
    trajectory_started=clock()
    log_every=max(1,round(m['rate_hz']/10))
    def transmit(command):
        nonlocal previous_send
        # Process feedback before waiting; subtract its cost from the remaining period.
        # A slow step moves the schedule forward: never catch up with a command burst.
        if previous_send is not None:
            remaining=previous_send+period-clock()
            if remaining>0:wait(remaining)
        check()  # Stop/VLM/pause may have changed during the wait.
        previous_send=clock()
        send(command)
    for i in range(count+1):
        feedback()
        command=smooth_point(start[:7],target[:7],i,count)+smooth_point(start[7:],target[7:],i,count)
        transmit(command)
        if i==0 or i==count or i % log_every==0:
            emit('paired_motion_command',index=i,command_rad=command)
    trajectory_finished=clock()
    emit('paired_motion_trajectory_finished',planned_seconds=duration,
         command_seconds=trajectory_finished-trajectory_started,steps=count,
         command_samples=count+1,command_log_hz=10)
    deadline=clock()+m['arrival_timeout'];stable=None;previous=None
    while True:
        stamp,q=feedback()
        if previous is not None and stamp<previous:raise RuntimeError('Paired feedback clock reversed')
        previous=stamp
        error=max(abs(a-b) for a,b in zip(q,target))
        stable=(stamp if stable is None else stable) if error<=m['arrival_tolerance'] else None
        if stable is not None and stamp-stable>=m['stable_seconds']:
            emit('paired_motion_arrived',measured=q,max_error_rad=error,
                 planned_seconds=duration,command_seconds=trajectory_finished-trajectory_started,
                 arrival_wait_seconds=clock()-trajectory_finished,total_seconds=clock()-trajectory_started)
            return
        if clock()>=deadline:
            raise TimeoutError(f'Paired arrival timeout: max_error={error:.5f} rad')
        transmit(target)
