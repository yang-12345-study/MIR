"""Local orchestrator: Eureka-style LLM reward search for the pursuit-evasion evader.

Each round: K independent LLM samples write compute_reward(); each candidate trains a
PPO Easy expert for --budget steps on the remote host (train_llmr.py, same pipeline as the
human-reward pool); the next round receives every candidate's code and training feedback.
Only Easy training/validation statistics are shown to the LLM (no Medium/Hard).
The API key is read from the ANTHROPIC_API_KEY environment variable.

python -I -X utf8 llm_reward_search.py --domain 3d --out ../llmr_search
"""
import argparse, concurrent.futures as cf, json, re, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_reward_env import STATE_DOC, load_fn

import os
SSH = os.environ.get('SSH_BIN', 'ssh'); SCP = os.environ.get('SCP_BIN', 'scp')
MODEL = os.environ.get('LLM_MODEL', 'claude-opus-5-5')

PHYS = {
    '3d': "3D point-mass kinematics. dt=0.05 s, max 2000 steps (100 s). Evader speed constant 200 m/s; it commands lateral/normal "
          "acceleration (|a|<=100 m/s^2, first-order lag tau=0.2 s); pitch limited to +-80 deg. Two pursuers at about 150 m/s "
          "(times a scenario difficulty factor), |a|<=80 m/s^2, proportional navigation N=3. Goal: sphere of radius 20 m about "
          "7.8 km ahead on the x-axis. Capture radius 80 m. Out of bounds when |e_pos| > 12 km. Typical start: several km from goal, "
          "pursuers placed between evader and goal.",
    'aero': "3D flight with aerodynamics. dt=0.05 s, max 2000 steps. Cruise altitude 2500 m; ground at altitude 0 (crash). Evader speed "
            "varies 140-260 m/s with drag (induced drag grows with commanded acceleration); acceleration capability shrinks with "
            "altitude/speed (structural limit 100 m/s^2). Two pursuers 120-240 m/s, structural limit 80 m/s^2, proportional "
            "navigation N=3. Goal: sphere of radius 20 m about 7.8 km ahead (x-axis) at 2500 m altitude. Capture radius 80 m. "
            "Out of bounds when |e_pos| > 12 km.",
}

SYSTEM = ("You are a reward engineer for deep reinforcement learning. You write dense reward functions in Python that make PPO "
          "learn a task quickly and reliably. You reason about the physics, the failure modes and the scale of each term.")


def task_prompt(domain):
    return f"""Task: an evader aircraft must reach a small goal region while two pursuing interceptors try to capture it.
Success = reaching the goal (event `goal`). Failures: `caught` (within capture radius of a pursuer), `oob`, `timeout`{', `crash`' if domain == 'aero' else ''}.

Physics ({domain}): {PHYS[domain]}

Training: PPO (SB3, 8 workers, gamma=0.999, rewards normalized by a running return std, clipped to +-10 after normalization),
training scenarios from an "Easy" distribution; the policy observes relative geometry and line-of-sight rates. Your function is the
ONLY reward signal (the original reward is discarded). It is called once per physical step.

{STATE_DOC}
Write exactly one Python function:

    def compute_reward(s, prev, a):
        ...
        return total, components   # total: float; components: dict name -> float (their sum should equal total)

Rules: no imports (np and math are available), no global state, no randomness, must be fast and must never raise or return
NaN/inf. Use the event flags for terminal bonuses/penalties. Return the components so that training feedback can be reported per term.
Put the final code in a single ```python block."""


def feedback_prompt(domain, history):
    lines = ["Below are the reward functions tried so far and what PPO achieved with each (training budget per candidate is fixed). "
             "Validation = successes out of 256 held-out Easy scenarios, measured during training. Episode statistics are from "
             "the last 300 training episodes of one worker (end_fraction: share of episodes ending in each event; mean_components: "
             "average per-episode sum of each returned component).", ""]
    for h in history:
        lines.append(f"### Candidate {h['name']}")
        lines.append("```python\n" + h['code'].strip() + "\n```")
        lines.append("Result: " + json.dumps(h['result'], ensure_ascii=False))
        lines.append("")
    lines.append("Analyse why the good candidates work and the bad ones fail (look at end_fraction, component magnitudes, "
                 "episode length, and the validation trend). Then write a NEW improved reward function that should reach higher "
                 "validation success faster. Give the full function in one ```python block.")
    return task_prompt(domain) + "\n\n" + "\n".join(lines)


def extract_code(text):
    blocks = re.findall(r"```python\s*\n(.*?)```", text, re.S)
    if not blocks: raise ValueError('no python block')
    return blocks[-1]


def dry_check(src, domain):
    fn = load_fn(src); rng = np.random.default_rng(0)
    def st(goal=False, caught=False):
        e = rng.normal(0, 1000, 3); pp = rng.normal(0, 1000, (2, 3)); g = np.array([7811.8, 0., 2500. if domain == 'aero' else 0.])
        return dict(step=10, max_steps=2000, dt=0.05, e_pos=e, p_pos=pp, goal_pos=g, d_goal=float(np.linalg.norm(e - g)),
                    d1=float(np.linalg.norm(e - pp[0])), d2=float(np.linalg.norm(e - pp[1])), dmin=500., theta_e=0.1, psi_e=0.2,
                    a_ey=10., a_ez=-5., a_max_y=100., a_max_z=100., v_e=200., v_p=150., goal_r=20., capture_r=80., bound_r=12000.,
                    scale=10000., altitude=float(e[2]), cruise_h=2500. if domain == 'aero' else 0., goal=goal, caught=caught,
                    oob=False, timeout=False, crash=False)
    for kw in ({}, {'goal': True}, {'caught': True}):
        out = fn(st(**kw), st(), np.array([0.3, -0.2]))
        r, comp = out
        assert np.isfinite(float(r)) and isinstance(comp, dict)


def ask(client, prompt, logdir):
    import anthropic
    logdir.mkdir(parents=True, exist_ok=True); (logdir / 'prompt.md').write_text(prompt, encoding='utf-8')
    msgs = [{'role': 'user', 'content': prompt}]
    for attempt in range(3):
        for k in range(6):
            try:
                with client.beta.messages.stream(model=MODEL, max_tokens=32000, system=SYSTEM, messages=msgs,
                                                 output_config={'effort': 'high'},
                                                 betas=['server-side-fallback-2026-07-01'], fallbacks='default') as s:
                    resp = s.get_final_message()
                break
            except anthropic.BadRequestError:
                raise
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError, anthropic.APIStatusError):
                time.sleep(20 * (k + 1))
        else:
            raise RuntimeError('API failed')
        if resp.stop_reason == 'refusal': raise RuntimeError('refusal')
        text = ''.join(b.text for b in resp.content if b.type == 'text')
        (logdir / f'response_{attempt}.md').write_text(text, encoding='utf-8')
        with open(logdir / 'usage.jsonl', 'a') as f:
            f.write(json.dumps(dict(model=resp.model, input=resp.usage.input_tokens, output=resp.usage.output_tokens)) + '\n')
        try:
            code = extract_code(text); dry_check(code, DOMAIN); return code
        except Exception as e:
            msgs += [{'role': 'assistant', 'content': resp.content},
                     {'role': 'user', 'content': f'The code failed a check: {type(e).__name__}: {e}. Return a corrected full function in one ```python block.'}]
    raise RuntimeError('no valid code')


def run(cmd, timeout=180, inp=None):
    for k in range(8):
        try:
            p = subprocess.run(cmd, input=inp, capture_output=True, timeout=timeout)
            if p.returncode == 0: return p.stdout.decode('utf-8', 'replace')
        except subprocess.TimeoutExpired:
            pass
        time.sleep(15 * (k + 1))
    raise RuntimeError('remote command failed: ' + ' '.join(cmd[:3]))


def rssh(host, command, **kw):
    return run([SSH, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=25', '-o', 'ServerAliveInterval=15', host, command], **kw)


def rput(host, files, remote_dir):
    run([SCP, '-q', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=25'] + [str(f) for f in files] + [f'{host}:{remote_dir}/'], timeout=600)


def main():
    global DOMAIN
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=['3d', 'aero']); ap.add_argument('--structure', default='direct')
    ap.add_argument('--host', required=True, help='ssh host alias of the training machine'); ap.add_argument('--root', required=True, help='project root on that machine')
    ap.add_argument('--k', type=int, default=6); ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--budget', type=int, default=10_000_000); ap.add_argument('--val-interval', type=int, default=2_000_000)
    ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); DOMAIN = a.domain
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'], max_retries=4, timeout=1800)
    out = Path(a.out) / a.domain; out.mkdir(parents=True, exist_ok=True)
    host = a.host; R = a.root
    rssh(host, f'mkdir -p {R}/llmr/{a.domain}')
    rput(host, [HERE / 'llm_reward_env.py', HERE / 'train_llmr.py', HERE / 'llmr_collect.py'], f'{R}/code')
    hostcfg = json.loads(rssh(host, f'cat {R}/queue/host.json')); hostcfg['budget'] = 8 * a.k
    history = json.loads((out / 'history.json').read_text()) if (out / 'history.json').exists() else []
    for rnd in range(1 + max([h['round'] for h in history], default=-1), a.rounds):
        rdir = out / f'round{rnd}'; rdir.mkdir(exist_ok=True)
        prompt = task_prompt(a.domain) if rnd == 0 else feedback_prompt(a.domain, history)
        with cf.ThreadPoolExecutor(a.k) as ex:
            futs = {ex.submit(ask, client, prompt, rdir / f'c{i}'): i for i in range(a.k) if not (rdir / f'c{i}' / 'reward.py').exists()}
            for f in cf.as_completed(futs):
                i = futs[f]
                try: (rdir / f'c{i}' / 'reward.py').write_text(f.result(), encoding='utf-8')
                except Exception as e: (rdir / f'c{i}' / 'error.txt').write_text(repr(e), encoding='utf-8')
        cands = [i for i in range(a.k) if (rdir / f'c{i}' / 'reward.py').exists()]
        remote = f'{R}/llmr/{a.domain}/round{rnd}'
        rssh(host, f'mkdir -p {remote}/rewards {remote}/runs')
        files = []
        for i in cands:
            f = rdir / f'r{rnd}c{i}.py'; f.write_text((rdir / f'c{i}' / 'reward.py').read_text(encoding='utf-8'), encoding='utf-8'); files.append(f)
        rput(host, files, f'{remote}/rewards')
        jobs = []
        for i in cands:
            name = f'r{rnd}c{i}'; o = f'{remote}/runs/{name}'
            jobs.append(dict(id=name, cost=8, cwd=f'{R}/code', out=o, done=dict(file=o + '/completed.json'),
                             cmd=['{PY}', '-u', 'train_llmr.py', '--domain', a.domain, '--reward-id', 'R00', '--structure', a.structure,
                                  '--workers', '8', '--seed', str(a.seed), '--reward-code', f'{remote}/rewards/{name}.py', '--tag', name,
                                  '--budget', str(a.budget), '--validation-interval', str(a.val_interval), '--output', o]))
        (rdir / 'jobs.json').write_text(json.dumps(jobs, indent=1)); (rdir / 'host.json').write_text(json.dumps(hostcfg, indent=1))
        rput(host, [rdir / 'jobs.json', rdir / 'host.json', HERE / 'rcqueue.py'], remote)
        py = hostcfg['python'][0]
        rssh(host, f'cd {remote} && ([ -f queue.out ] || (nohup setsid {py} rcqueue.py > queue.out 2>&1 < /dev/null &)); echo ok')
        while True:
            time.sleep(300)
            try:
                txt = rssh(host, f'cd {remote} && {py} {R}/code/llmr_collect.py {remote}', timeout=240)
                res = json.loads(txt[txt.index('LLMR') + 4:].strip().splitlines()[0])
                st = json.loads(rssh(host, f'cat {remote}/status.json'))
            except Exception:
                continue
            (rdir / 'progress.json').write_text(json.dumps(dict(status=dict(completed=st['completed'], running=list(st['running']),
                                                failed=st['failed']), runs=res), indent=1))
            if not st['pending'] and not st['running']: break
        for i in cands:
            name = f'r{rnd}c{i}'; r = res.get(name, {})
            val = r.get('validation', [])
            result = dict(validation=[(v['steps'], v['successes']) for v in val],
                          best_successes=max([v['successes'] for v in val], default=None), episodes=r.get('episodes'),
                          finished=r.get('done', False))
            history.append(dict(round=rnd, name=name, code=(rdir / f'c{i}' / 'reward.py').read_text(encoding='utf-8'), result=result))
        (out / 'history.json').write_text(json.dumps(history, indent=1, ensure_ascii=False))
    best = max(history, key=lambda h: (h['result']['best_successes'] or -1,
                                       -next((s for s, v in h['result']['validation'] if v == h['result']['best_successes']), 1e18)))
    (out / 'best.json').write_text(json.dumps(best, indent=1, ensure_ascii=False))
    print('BEST', best['name'], best['result']['best_successes'])


if __name__ == '__main__':
    main()
