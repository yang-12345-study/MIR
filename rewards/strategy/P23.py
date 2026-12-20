# Reward profile P23 (speed_bonus)
W = {'step': 0.05, 'prog': 1.0, 'safe': 0.5, 'danger': 0.5, 'ctrl': 0.01, 'goal': 1000.0, 'goal_time': 2000.0, 'caught': 220.0, 'oob': 220.0, 'timeout': 500.0}

def compute_reward(s, prev, a):
    if s['oob'] or s['crash']:
        return -W['oob'], {'terminal': -W['oob']}
    if s['goal']:
        r = W['goal'] + W['goal_time'] * max(0.0, 2000.0 - s['step']) / 2000.0
        return r, {'terminal': r}
    if s['caught']:
        return -W['caught'], {'terminal': -W['caught']}
    c = {'step': -W['step'],
         'prog': W['prog'] * (prev['d_goal'] - s['d_goal']) / 10.0,
         'safe': W['safe'] * (s['dmin'] - prev['dmin']) / 10.0,
         'danger': -W['danger'] * max(0.0, 1.0 - s['dmin'] / 1500.0),
         'ctrl': -W['ctrl'] * 0.5 * float(a[0] * a[0] + a[1] * a[1])}
    if s['timeout']:
        c['terminal'] = -W['timeout']
    return sum(c.values()), c
