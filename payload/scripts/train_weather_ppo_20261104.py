"""Single-process, resumable five-site weather PPO; execute inside existing container."""
from pathlib import Path
import argparse, csv, hashlib, json, os, pickle, random, shutil, sys, time, traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.{time.time_ns()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    for attempt in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(min(0.02 * (attempt + 1), 0.2))


def prepare(plan, site):
    """Immutable original and generated weather bank; one private mutable active input copy."""
    from weather_scenario_bank_160 import station_phenology
    from build_217YCA_yca_lowIC_weather_scenario_bank_v1_fixed_width import perturb_weather
    spec = plan['sites'][site]
    bank = ROOT / plan['output_root'] / 'weather' / site
    marker = bank / 'manifest.json'
    if marker.exists():
        rows = json.loads(marker.read_text())
        assert all(digest(ROOT / x['path']) == x['sha256'] for x in rows)
        return rows
    bank.mkdir(parents=True, exist_ok=False)
    source = ROOT / spec['input_root'] / site
    phen = station_phenology(ROOT / 'data/observed_phenology_dates_standardized.csv')[spec['station']]
    rows = []
    prefix = 'CN' + site
    validation_years=plan.get('validation_years',list(range(2014,2024)))
    assert not set(spec['train_years']) & set(validation_years),'Training/validation years overlap'
    years = sorted(set(spec['train_years']) | set(validation_years))
    for year in years:
        src = source / f'{prefix}{year % 100:02d}01.WTH'
        if not src.exists():
            matches = list(source.glob(f'{prefix}{year % 100:02d}01*.WTH'))
            assert len(matches) == 1, (site, year, matches)
            src = matches[0]
        variants = plan['augmentation']['variants'] if year in spec['train_years'] else [{'name': 'original', 'rain_multiplier': 1., 'window': 'none'}]
        for variant in variants:
            dst = bank / variant['name'] / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if variant['name'] == 'original':
                shutil.copy2(src, dst)
            else:
                perturb_weather(src, dst, year, year, phen, variant['rain_multiplier'], variant['window'])
            # Verify columns, dates and rounding using the exact saved WTH, not pre-rounded values.
            from sy_forecast_calendar_driver_085 import read_actual_wth
            before, after = read_actual_wth(src), read_actual_wth(dst)
            for line in dst.read_text().splitlines():
                parts=line.split()
                if parts and parts[0].isdigit() and len(parts[0])==7:
                    assert len(line)==31, f'Invalid DSSAT fixed-width weather row: {dst}: {line!r}'
                    fixed=[float(line[start:start+6]) for start in [7,13,19,25]]
                    assert fixed==[float(x) for x in parts[1:5]],'Fixed-width and whitespace weather parsers disagree'
            assert before.keys() == after.keys()
            assert all(a['rain'] >= 0 and a['tmin'] <= a['tmax'] for a in after.values())
            assert all(all(before[d][k] == after[d][k] for k in ['srad', 'tmin', 'tmax']) for d in before)
            rows.append(dict(year=year, variant=variant['name'], path=dst.relative_to(ROOT).as_posix(),
                             sha256=digest(dst), source=src.relative_to(ROOT).as_posix(), source_sha256=digest(src),
                             rain_multiplier=variant['rain_multiplier'], window=variant['window']))
    write(marker, rows)
    return rows


def train(args):
    run_started=time.time()
    import numpy as np, torch, gymnasium as gym
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from ppo_optimization_logging_104 import LoggedMaskablePPO
    from weather_ppo_adapter_20261104 import setup
    plan = json.loads((ROOT / args.config).read_text())
    batch = ROOT / plan['output_root']
    out = batch / 'runs' / args.site / args.arm / f'seed{args.seed}' / args.phase
    if out.exists() and not args.resume:
        raise FileExistsError(f'Existing run; choose --resume or a new output_root: {out}')
    out.mkdir(parents=True, exist_ok=args.resume)
    import fcntl
    run_lock=(out/'worker.lock').open('a')
    fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config_hash = digest(ROOT / args.config)
    if args.resume:
        assert json.loads((out / 'run_config.json').read_text())['config_sha256'] == config_hash
    record_name=f'resume_request_{time.time_ns()}.json' if args.resume else 'run_config.json'
    write(out / record_name, dict(config_sha256=config_hash, plan=plan, arguments=vars(args)))
    rows = prepare(plan, args.site)
    spec = dict(plan['sites'][args.site])
    active = out / 'active_inputs'
    if not active.exists():
        target=active/args.site
        target.mkdir(parents=True)
        for source in (ROOT/spec['input_root']/args.site).iterdir():
            if source.is_file():shutil.copy2(source,target/source.name)
    spec['effective_input_root'] = active.relative_to(ROOT).as_posix()
    setup_data = setup(plan, spec, args.site, args.seed, out)
    make = setup_data['make']
    check = setup_data['check_observation']
    base_dim = spec['base_observation_dim']
    kwargs = setup_data['kwargs']
    # set_num_threads is done in the adapter before loading any model.
    total = plan['smoke_steps'] if args.phase != 'formal' else plan['formal_steps']
    n_steps = int(kwargs['n_steps'])
    actual = ((total + n_steps - 1) // n_steps) * n_steps
    if args.phase != 'formal' and actual <= n_steps:
        raise ValueError('smoke_timesteps must exceed n_steps to test a genuine mid-training interruption')
    metrics = out / 'ppo_optimization_metrics.csv'
    steps_path = out / 'training_steps.jsonl'
    step_log = steps_path.open('a' if args.resume else 'x', buffering=1)
    episode_log = (out / 'episodes.jsonl').open('a' if args.resume else 'x', buffering=1)

    class WeatherEnv(gym.Env):
        def __init__(self):
            self.live = None
            self.rng = np.random.default_rng(args.seed)
            self.weather_rng = np.random.default_rng(plan['augmentation']['weather_seed'] + args.seed)
            self.year = None
            self.variant = None
            self.actions = []
            self.episode = 0
            self.counter = 0
            self.restoring = False
            self.open_episode(spec['train_years'][0], 'original')
            self.action_space = self.live.action_space
            from gymnasium import spaces
            self.observation_space = self.live.observation_space if args.arm in ('forecast', 'joint') else spaces.Box(
                self.live.observation_space.low[:base_dim], self.live.observation_space.high[:base_dim], dtype=np.float32)

        def open_episode(self, year, variant):
            if self.live is not None:
                self.live.close()
                self.live = None
                import gc
                gc.collect()
            self.year, self.variant = int(year), variant
            row = next(x for x in rows if x['year'] == year and x['variant'] == variant)
            dst = active / args.site / Path(row['source']).name
            shutil.copy2(ROOT / row['path'], dst)
            self.live = make(year, f'episode_{self.episode}_{time.time_ns()}', False)
            self.actions = []
            return row

        def policy_obs(self, obs):
            return obs if args.arm in ('forecast', 'joint') else obs[:base_dim].copy()

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.episode += 1
            year = int(self.rng.choice(spec['train_years']))
            variant = str(self.weather_rng.choice([v['name'] for v in plan['augmentation']['variants']])) if args.arm in ('augmentation', 'joint') else 'original'
            row = self.open_episode(year, variant)
            obs, info = self.live.reset()
            check(self.live, obs)
            # Verify the runtime driver has exactly the selected generated rainfall.
            from sy_forecast_calendar_driver_085 import read_actual_wth
            bank_records = read_actual_wth(ROOT / row['path'])
            for date, values in bank_records.items():
                if date in self.live.actual_driver_records:
                    assert all(abs(values[k] - self.live.actual_driver_records[date][k]) < 1e-5 for k in values)
            episode_log.write(json.dumps(dict(episode=self.episode, year=year, variant=variant, weather=row, step=self.counter)) + '\n')
            return self.policy_obs(obs), info

        def action_masks(self):
            return self.live.action_masks()

        def step(self, action):
            action = int(np.asarray(action).item())
            assert self.action_masks()[action]
            obs_before = self.live.last_raw_enhanced_obs.copy()
            date = check(self.live, obs_before)
            obs, reward, term, trunc, info = self.live.step(action)
            assert np.isfinite(obs).all() and np.isfinite(reward)
            self.actions.append(action)
            if not self.restoring:
                self.counter += 1
                ai = self.live.last_action_info
                step_log.write(json.dumps(dict(step=self.counter, episode=self.episode, year=self.year, variant=self.variant,
                    date=str(date), action=action, I=float(ai['safe_action_amir']), N=float(ai['safe_action_anfer']),
                    reward=float(reward), terminated=bool(term), truncated=bool(trunc), obs=self.policy_obs(obs_before).tolist())) + '\n')
            return self.policy_obs(obs), reward, term, trunc, info

        def close(self):
            if self.live is not None:
                self.live.close()
                self.live = None

    env = WeatherEnv()

    def save(folder, model):
        if (folder / 'COMPLETE').exists():
            return
        folder.mkdir(exist_ok=False, parents=True)
        step_log.flush(); episode_log.flush()
        model.save(folder / 'model.zip')
        monitor = model.get_env().envs[0]
        v = dict(step=model.num_timesteps, year=env.year, variant=env.variant, actions=env.actions,
                 episode=env.episode, counter=env.counter, year_rng=env.rng.bit_generator.state,
                 weather_rng=env.weather_rng.bit_generator.state, python_rng=random.getstate(),
                 numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                 last_obs=model._last_obs, starts=model._last_episode_starts,
                 monitor={k:getattr(monitor,k) for k in ['needs_reset','rewards','total_steps','episode_returns','episode_lengths','episode_times','current_reset_info']},
                 episode_num=model._episode_num, info_buffer=model.ep_info_buffer, success_buffer=model.ep_success_buffer,
                 config_sha256=config_hash, steps_bytes=step_log.tell(), episodes_bytes=episode_log.tell())
        with (folder / 'state.pkl').open('xb') as f:
            pickle.dump(v, f); f.flush(); os.fsync(f.fileno())
        write(folder / 'hashes.json', {p.name:digest(p) for p in folder.iterdir() if p.is_file()})
        (folder / 'COMPLETE').write_text(str(model.num_timesteps))
        write(out / 'latest_recovery.json', dict(path=folder.relative_to(ROOT).as_posix(), step=model.num_timesteps))

    class PlannedStop(Exception):
        pass

    class Callback(BaseCallback):
        def _on_rollout_start(self):
            step = self.model.num_timesteps
            if step and step % (max(1, plan['checkpoint_interval'] // n_steps) * n_steps) == 0:
                save(out / 'recovery' / f'step_{step}', self.model)
            if args.stop_after and step >= args.stop_after:
                save(out / 'recovery' / f'step_{step}', self.model)
                raise PlannedStop()
            if step and (batch/'STOP_REQUESTED').exists() and (batch/'STOP_REQUESTED').stat().st_mtime>run_started:
                save(out / 'recovery' / f'step_{step}', self.model)
                raise PlannedStop()

        def _on_step(self):
            if self.model.num_timesteps % 16 == 0:
                import psutil
                proc=psutil.Process()
                rss=proc.memory_info().rss
                for child in proc.children(recursive=True):
                    try:rss+=child.memory_info().rss
                    except psutil.Error:pass
                if rss>plan['memory']['worker_rss_limit_mib']*1024**2:
                    raise MemoryError('Worker process tree exceeded configured RSS limit; last complete recovery bundle is retained')
            if self.model.num_timesteps % n_steps == 0:
                write(out / 'progress.json', dict(status='training', step=self.model.num_timesteps,
                      target=total, actual_target=actual, updates=self.model._n_updates, pid=os.getpid()))
            return True

    try:
        if args.resume:
            folder = ROOT / json.loads((out / 'latest_recovery.json').read_text())['path']
            assert (folder / 'COMPLETE').exists()
            assert all(digest(folder / name) == h for name,h in json.loads((folder / 'hashes.json').read_text()).items())
            with (folder / 'state.pkl').open('rb') as f:
                v = pickle.load(f)
            assert v['config_sha256'] == config_hash
            # Preserve any crash tail before restoring logs to the committed boundary.
            for path, size in [(steps_path,v['steps_bytes']), (out/'episodes.jsonl',v['episodes_bytes'])]:
                if path.stat().st_size != size:
                    shutil.copy2(path, path.with_name(path.name + f'.crash_tail_{time.time_ns()}'))
                    with path.open('r+b') as f:
                        f.truncate(size)
            env.episode = v['episode']
            env.open_episode(v['year'], v['variant'])
            obs, _ = env.live.reset()
            env.restoring = True
            for action in v['actions']:
                obs, _, term, trunc, _ = env.step(action)
                assert not term and not trunc
            env.restoring = False
            assert np.array_equal(obs, v['last_obs'][0]), 'DSSAT recovery observation mismatch'
            env.counter = v['counter']
            env.rng.bit_generator.state = v['year_rng']; env.weather_rng.bit_generator.state = v['weather_rng']
            model = LoggedMaskablePPO.load(folder/'model.zip', env=env, device='cpu', force_reset=False)
            model._last_obs=v['last_obs']; model._last_episode_starts=v['starts']
            for k,value in v['monitor'].items(): setattr(model.get_env().envs[0],k,value)
            model._episode_num=v['episode_num']; model.ep_info_buffer=v['info_buffer']; model.ep_success_buffer=v['success_buffer']
            random.setstate(v['python_rng']); np.random.set_state(v['numpy_rng']); torch.set_rng_state(v['torch_rng'])
            # Drop metric rows beyond committed recovery; preserve original as crash evidence.
            if metrics.exists():
                with metrics.open() as f: reader=csv.DictReader(f); fields=reader.fieldnames; saved=list(reader)
                kept=[r for r in saved if int(r['timesteps']) <= v['step']]
                if len(kept)!=len(saved):
                    shutil.copy2(metrics,metrics.with_name(f'metrics_crash_tail_{time.time_ns()}.csv'))
                    with metrics.open('w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(kept)
            model.optimization_log_path=str(metrics)
            write(out/'restore_check.json', dict(status='passed', step=v['step'], observation_equal=True))
        else:
            model = LoggedMaskablePPO('MlpPolicy', env, seed=args.seed, device='cpu', verbose=1, **kwargs)
            model.set_optimization_log(metrics)
        model.set_logger(configure(str(out / f'sb3_session_{time.time_ns()}'), ['stdout','csv','json']))
        write(out/'effective_ppo.json', kwargs)
        model.learn(total_timesteps=max(0, actual-model.num_timesteps), reset_num_timesteps=not args.resume, callback=Callback())
        save(out/'recovery'/f'step_{model.num_timesteps}',model)
        model.save(out/'final_model.zip')
        write(out/'result.json',dict(status='completed', requested_steps=total, actual_steps=model.num_timesteps,
                                    updates=model._n_updates, site=args.site, arm=args.arm, seed=args.seed))
    except PlannedStop:
        write(out/'result.json',dict(status='planned_interruption',step=model.num_timesteps))
    finally:
        env.close(); step_log.close(); episode_log.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/weather_ppo_20261104_v2.json')
    p.add_argument('--site',required=True,choices=['SY','HL','LC','FQ','YC'])
    p.add_argument('--arm',required=True,choices=['augmentation','forecast','joint'])
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--phase',choices=['smoke','recovery_test','formal'],default='smoke')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after',type=int,default=0)
    p.add_argument('--evaluate',action='store_true')
    args=p.parse_args()
    plan=json.loads((ROOT/args.config).read_text())
    write(ROOT/plan['output_root']/'worker_pid.json',dict(pid=os.getpid(),site=args.site,seed=args.seed,phase=args.phase))
    if args.evaluate:
        evaluate(args)
    else:
        train(args)


def evaluate(args):
    import numpy as np
    from ppo_optimization_logging_104 import LoggedMaskablePPO
    from weather_ppo_adapter_20261104 import setup
    plan=json.loads((ROOT/args.config).read_text());spec=dict(plan['sites'][args.site])
    out=ROOT/plan['output_root']/'runs'/args.site/args.arm/f'seed{args.seed}'/args.phase
    evaluation=out/'evaluation';evaluation.mkdir(exist_ok=False)
    setup_data=setup(plan,spec,args.site,args.seed,evaluation)
    model=LoggedMaskablePPO.load(out/'final_model.zip',device='cpu')
    results=[]
    for year in plan.get('validation_years',list(range(2014,2024))):
        env=None
        try:
            env=setup_data['make'](year,f'eval_{year}',True)
            obs,info=env.reset();total_i=total_n=0.
            with (evaluation/f'{year}_steps.jsonl').open('x') as f:
                for step in range(260):
                    date=setup_data['check_observation'](env,obs)
                    policy_obs=obs if args.arm in ('forecast','joint') else obs[:spec['base_observation_dim']]
                    mask=env.action_masks()
                    action=int(model.predict(policy_obs,action_masks=mask,deterministic=True)[0])
                    obs,reward,term,trunc,info=env.step(action)
                    ai=env.last_action_info;total_i+=float(ai['safe_action_amir']);total_n+=float(ai['safe_action_anfer'])
                    f.write(json.dumps(dict(step=step,date=str(date),action=action,I=float(ai['safe_action_amir']),N=float(ai['safe_action_anfer']),reward=float(reward)))+'\n')
                    if term or trunc:break
            assert term and not trunc
            tmp=Path(env.unwrapped._tmp_folder)
            for name in ['Summary.OUT','SoilWat.OUT','PlantGro.OUT']:
                if (tmp/name).exists():shutil.copy2(tmp/name,evaluation/f'{year}_{name}')
            lines=(tmp/'Summary.OUT').read_text(errors='replace').splitlines()
            header=next(x for x in lines if x.startswith('@'))
            record=next(x for x in reversed(lines) if x.strip() and x.lstrip()[0].isdigit())
            def value(key):
                end=header.index(key)+len(key);return float(record[end-5:end])
            i,n,y=value('IRCM'),value('NICM'),value('HWAM')
            assert abs(i-total_i)<1e-4 and abs(n-total_n)<1e-4
            result=dict(year=year,yield_kg_ha=y,irrigation_mm=i,nitrogen_kg_ha=n,PFP_N=None if n==0 else y/n,steps=step+1)
            if 'ETCP' in header:
                result['ETCP_mm']=value('ETCP')
                result['WP_ET_kg_m3']=None if result['ETCP_mm']<=0 else y/(10*result['ETCP_mm'])
            results.append(result);write(evaluation/'yearly_results.json',results)
        finally:
            if env is not None:env.close()
    with (evaluation/'yearly_results.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    write(evaluation/'result.json',dict(status='completed',years=len(results),weather='original_only'))


if __name__=='__main__':
    main()
