"""Fixed audited demonstration entry references; no ROS node or model on import."""
from pathlib import Path
from .recovery_entry import measured_arm_reference, joints


def validate_baseline(spec):
    mode = spec.setdefault('recovery_entry_mode', 'anchor')
    if mode not in ('anchor', 'bag_initial', 'visual_precontact', 'approach_center', 'current'):
        raise ValueError('recovery_entry_mode must be anchor, bag_initial, visual_precontact, approach_center or current')
    if mode=='current' and spec.get('pre_recovery_release',{}).get('enabled'):
        raise ValueError('Current-pose entry must preserve EEF; disable pre_recovery_release')
    if mode == 'approach_center':
        if not spec.get('task_anchor',{}).get('enabled'):raise ValueError('approach_center requires shared motion infrastructure')
        from .approach_entry import load_reference
        references=spec.get('approach_center_references',{})
        expected=set(spec.get('skill_profiles',{'front':None,'multi':None,'right':None}))-{'normal'}
        if set(references)!=expected:raise ValueError('Require approach center references for every configured Recovery')
        for skill,path in references.items():load_reference(path,skill)
    if mode == 'visual_precontact':
        if not spec.get('task_anchor', {}).get('enabled') or not spec.get('qwen_service_url'):
            raise ValueError('visual_precontact requires shared motion infrastructure and Qwen service')
        from .precontact_entry import validate_options
        expected=set(spec.get('skill_profiles',{'front':None,'multi':None,'right':None}))-{'normal'}
        validate_options(spec['precontact_entry'],expected_skills=expected)
    if mode == 'bag_initial':
        if not spec.get('task_anchor', {}).get('enabled'):
            raise ValueError('bag_initial requires shared task_anchor feedback/motion infrastructure enabled')
        references = spec.get('recovery_initial_bags', {})
        if set(references) != {'front', 'multi', 'right'}:
            raise ValueError('recovery_initial_bags requires front/multi/right')
        for path in references.values():
            choose_bag(path)


def choose_bag(path):
    path = Path(path)
    if path.is_file() and path.suffix == '.bag':
        return path
    raise ValueError(f'Configure an explicit fixed .bag file, not a directory: {path}')


def load_reference(path, topic, slices, lower, upper):
    import rosbag
    path = choose_bag(path)
    with rosbag.Bag(str(path)) as bag:
        for _, message, stamp in bag.read_messages(topics=[topic]):
            if getattr(message, '_type', None) != 'kuavo_msgs/sensorsData':
                raise ValueError('Initial pose requires measured kuavo_msgs/sensorsData')
            q = measured_arm_reference(message, slices)
            if any(not lo <= value <= hi for value, lo, hi in zip(q, joints(lower,14), joints(upper,14))):
                raise ValueError('Initial bag pose outside joint limits')
            return dict(bag_path=str(path.resolve()), topic=topic, bag_time_s=stamp.to_sec(),
                        arm_slices=slices, target=q, source='first measured arm message; radians')
    raise ValueError(f'No measured arm frame in {path}: {topic}')


def enter(skill, reference, config, read, move, emit, move_both=None, state_prefix="BAG_INITIAL", gripper_check=None):
    """Direct sequential arm interpolation, using the existing checked motion sender."""
    _, current = read()
    if gripper_check is not None:
        gripper_check(current)
    elif any(abs(current[i]) > config['open_threshold'] for i in (7,15)):
        raise RuntimeError('Bag initial entry requires both hands open; will not release a held parcel')
    target = joints(reference['target'],14)
    for offset, start in ((0,0),(7,8)):
        if max(abs(a-b) for a,b in zip(current[start:start+7],target[offset:offset+7])) > config['max_transition_delta']:
            raise RuntimeError('Bag initial entry exceeds direct interpolation displacement bound')
    emit('state', state=state_prefix+'_PREPOSITIONING', requested_skill=skill, reference=reference)
    if move_both is not None:
        move_both(target)
    else:
        order = ('right','left') if skill in ('right','fallen') else ('left','right')
        for side in order:
            start, offset = (0,0) if side == 'left' else (8,7)
            _, measured = read()
            q = target[offset:offset+7]
            if max(abs(a-b) for a,b in zip(measured[start:start+7],q)) > config['motion']['arrival_tolerance']:
                move(side,q)
    _, measured = read()
    if gripper_check is not None:
        gripper_check(measured)
    elif any(abs(measured[i]) > config['open_threshold'] for i in (7,15)):
        raise RuntimeError('Hands closed during bag initial entry')
    actual = measured[:7]+measured[8:15]
    tolerance = config.get('bag_initial_final_tolerance', config['motion']['arrival_tolerance'])
    errors = [desired-value for value,desired in zip(actual,target)]
    worst = max(range(14),key=lambda i:abs(errors[i]))
    joint = f"{'left' if worst < 7 else 'right'}_joint_{worst % 7 + 1}"
    emit('bag_initial_final_feedback', requested_skill=skill, target=target, measured=actual,
         error_rad=errors, worst_joint=joint, max_error_rad=abs(errors[worst]), tolerance=tolerance)
    if abs(errors[worst]) > tolerance:
        raise RuntimeError(f'Bag initial pose not reached: {joint}, max_error={abs(errors[worst]):.5f} rad, tolerance={tolerance:.5f} rad')
    emit('state', state=state_prefix+'_READY', requested_skill=skill, reference=reference)


def load_last_command(path, lower, upper):
    """Same target as menu 6: last /kuavo_arm_traj position, degrees -> radians."""
    import math
    import rosbag
    path=choose_bag(path)
    result=None
    with rosbag.Bag(str(path)) as bag:
        for _,message,stamp in bag.read_messages(topics=['/kuavo_arm_traj']):
            target=[math.radians(x) for x in joints(message.position,14)]
            result=dict(bag_path=str(path.resolve()),topic='/kuavo_arm_traj',bag_time_s=stamp.to_sec(),
                        target=target,source='last arm command; recorded degrees converted to radians; menu 6 target')
    if result is None:raise ValueError(f'No /kuavo_arm_traj command in {path}')
    if any(not lo<=q<=hi for q,lo,hi in zip(result['target'],joints(lower,14),joints(upper,14))):
        raise ValueError('Last bag command outside joint limits')
    return result
