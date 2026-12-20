"""Historical SAC command structure, independent of the learning algorithm."""
import math
import numpy as np

PN_CONFIG = {
    '3d': {'N': 3.0, 'pn_clip_ratio': 1.0, 'residual_ratio': .35},
    'aero': {'N': 3.0, 'pn_clip_ratio': .60, 'residual_ratio': .60},
}


def command(core, action, domain):
    p = core.p
    cfg = PN_CONFIG[domain]
    u = np.clip(np.asarray(action, dtype=float).reshape(2), -1., 1.)
    theta, psi = float(core.theta_e), float(core.psi_e)
    ct = max(1e-6, math.cos(theta))
    if domain == '3d':
        speed = p.v_e
        direction = np.array([math.cos(theta)*math.cos(psi), math.sin(theta),
                              -math.cos(theta)*math.sin(psi)])
    else:
        speed = core.v_e
        direction = np.array([math.cos(theta)*math.cos(psi),
                              math.cos(theta)*math.sin(psi), math.sin(theta)])
    # Match the frozen source's float32 velocity construction before differencing.
    direction = direction.astype(np.float32)
    velocity = speed * direction
    dx, dy, dz = [float(v) for v in np.array(p.goal_pos, dtype=np.float32) - core.e_pos]
    dvx, dvy, dvz = [-float(v) for v in velocity]
    radius2 = max(dx*dx + dy*dy + dz*dz, 1.)
    if domain == '3d':
        horizontal2 = max(dx*dx + dz*dz, 1.)
        horizontal = math.sqrt(horizontal2)
        yaw_rate = (dz*dvx - dx*dvz)/horizontal2
        horizontal_rate = (dx*dvx + dz*dvz)/horizontal
        pitch_rate = (horizontal*dvy - dy*horizontal_rate)/radius2
        limits = np.array([p.a_max_ey, p.a_max_ez], dtype=float)
    else:
        horizontal2 = max(dx*dx + dy*dy, 1.)
        horizontal = math.sqrt(horizontal2)
        yaw_rate = (dx*dvy - dy*dvx)/horizontal2
        horizontal_rate = (dx*dvx + dy*dvy)/horizontal
        pitch_rate = (horizontal*dvz - dz*horizontal_rate)/radius2
        limits = np.asarray(core._aero_a_max_e(core._rho(float(core.e_pos[2])), speed), dtype=float)
    pn_raw = np.array([cfg['N']*pitch_rate*speed,
                       -cfg['N']*yaw_rate*speed*ct])
    pn = np.clip(pn_raw, -cfg['pn_clip_ratio']*limits, cfg['pn_clip_ratio']*limits)
    residual = u * cfg['residual_ratio'] * limits
    raw = pn + residual
    applied = np.clip(raw, -limits, limits)
    return {'pn_raw': pn_raw, 'pn_command': pn, 'residual_raw': u,
            'residual_scaled': residual, 'command_before_limits': raw,
            'command_applied_expected': applied, 'limits': limits}
