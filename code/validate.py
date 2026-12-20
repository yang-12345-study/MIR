import hashlib
import numpy as np


def fingerprint(norm):
    return hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in
        [norm.obs_rms.mean,norm.obs_rms.var,norm.obs_rms.count,norm.ret_rms.mean,norm.ret_rms.var,norm.ret_rms.count])).hexdigest()


def evaluate(model,norm,vector,cases):
    before=fingerprint(norm);vector.env_method('rewind');obs=vector.reset();records={};iterations=0
    while len(records)<len(cases):
        action,_=model.predict(norm.normalize_obs(obs),deterministic=True)
        obs,_,dones,infos=vector.step(action);iterations+=1
        for done,info in zip(dones,infos):
            case_id=info.get('validation_case_id')
            if not done or case_id is None:continue
            assert case_id not in records
            flags=[k[5:] for k in ['done_goal','done_caught','done_crash','done_oob','done_timeout'] if info.get(k,False)]
            assert flags
            records[case_id]={'case_id':case_id,'initial_hash':info['validation_initial_hash'],
                'success':bool(info.get('done_goal',False)),'terminal_flags':flags,
                'physical_steps':info['validation_physical_steps'],'raw_return':info['validation_raw_return'],
                'reward_components':info.get('reward_terms_episode',{})}
        assert iterations<=2000*(len(cases)//vector.num_envs+2)
    assert set(records)=={c['id'] for c in cases}
    assert before==fingerprint(norm)
    ordered=[records[c['id']] for c in cases];successes=sum(r['success'] for r in ordered)
    return {'cases':len(cases),'successes':successes,'success_rate':successes/len(cases),
        'normalizer_statistics_unchanged':True,'records':ordered}
