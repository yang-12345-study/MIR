def compute_reward(s, prev, a):
    c = {}
    c['progress'] = 0.01 * (prev['d_goal'] - s['d_goal'])
    c['ctrl'] = -0.001 * float(np.dot(a, a))
    c['term'] = 100.0 if s['goal'] else (-50.0 if (s['caught'] or s['oob'] or s['crash']) else 0.0)
    return sum(c.values()), c
