"""NumPy PPO for HAICK26 Rescue Run (V2 API). Resumable; optional multi-process rollouts.
Usage: python train/ppo.py --minutes 4 --out runs/a --workers 1
"""
import argparse, os, sys, time, json, pickle
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "train"))
from nnpolicy import *

def _worker_init(fast_sim):
    """Runs once in every rollout process (and in the main process for evaluation)."""
    if fast_sim:
        import tools.fast_sim  # noqa: F401  bit-identical vectorized LiDAR, training only

GAMMA, LAM = 0.997, 0.95
REW_SCALE = 5.0

# ---------------- rollout (runs in worker or main) ----------------
_env = None
def _get_env(split):
    global _env
    if _env is None:
        from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env
        _env = DroneRescueTrainingV2Env(split=split)
    return _env

def _dist_of(obs, task_slot):
    return obs[43 + task_slot * 11 + 2] * 250.0

def rollout(args):
    params, n_steps, seed, shape_k, split = args
    env = _get_env(split); rng = np.random.default_rng(seed)
    if not hasattr(rollout, "obs") or rollout.obs is None:
        rollout.obs, _ = env.reset(seed=int(seed)); rollout.ep = 0
    obs = rollout.obs
    std = np.exp(params["logstd"])
    O, M, A_t, A_c, LP, R, V, D = [], [], [], [], [], [], [], []
    stats = []
    for _ in range(n_steps):
        x = obs[None]
        _, _, logits, mean, v = forward(params, x)
        mask = mask_from_obs(x)
        ml = masked_logits(logits, mask)[0]
        pr = np.exp(ml - ml.max()); pr /= pr.sum()
        a_t = int(rng.choice(len(pr), p=pr))
        a_c = mean[0] + std * rng.standard_normal(N_CMD).astype(np.float32)
        lp = np.log(pr[a_t] + 1e-12) + float((-0.5 * ((a_c - mean[0]) / std) ** 2 - np.log(std) - 0.9189385).sum())
        act = np.zeros(N_TASKS + 1 + N_CMD, np.float32); act[a_t] = 1.0
        act[N_TASKS + 1:] = np.clip(a_c, -1, 1)
        # shaping: progress toward the *chosen* task (event-neutral; sums to ~0 over any loop)
        d0 = _dist_of(obs, a_t) if a_t < N_TASKS else None
        h0 = obs[10 + 32 - 4]  # health
        nobs, r, te, tr, info = env.step(act)
        shp = 0.0
        if d0 is not None and mask[0, a_t]:
            d1 = _dist_of(nobs, a_t)
            if nobs[43 + a_t * 11 + 6] > 0.5:
                shp += shape_k * (d0 - d1) / 10.0
        shp -= 2.0 * max(0.0, h0 - nobs[10 + 32 - 4]) if False else 0.0
        O.append(obs); M.append(mask[0]); A_t.append(a_t); A_c.append(a_c); LP.append(lp)
        R.append((r + shp) * REW_SCALE); V.append(float(v[0])); D.append(float(te or tr))
        obs = nobs
        if te or tr:
            stats.append((info["training_score"], info["feasible"], info["difficulty"], info["mandatory_progress"]))
            obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
    rollout.obs = obs
    _, _, _, _, vl = forward(params, obs[None])
    return dict(O=np.array(O, np.float32), M=np.array(M), At=np.array(A_t), Ac=np.array(A_c, np.float32),
                LP=np.array(LP, np.float32), R=np.array(R, np.float32), V=np.array(V, np.float32),
                D=np.array(D, np.float32), last_v=float(vl[0]), stats=stats)

def gae(R, V, D, last_v):
    T = len(R); adv = np.zeros(T, np.float32); g = 0.0
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else V[t + 1]
        nd = 1.0 - D[t]
        delta = R[t] + GAMMA * nv * nd - V[t]
        g = delta + GAMMA * LAM * nd * g
        adv[t] = g
    return adv, adv + V

# ---------------- PPO update with manual backprop ----------------
class Adam:
    def __init__(self, p, lr): self.lr = lr; self.m = {k: np.zeros_like(v) for k, v in p.items()}; self.v = {k: np.zeros_like(v) for k, v in p.items()}; self.t = 0
    def step(self, p, g, max_norm=0.5):
        n = np.sqrt(sum(float((x ** 2).sum()) for x in g.values()))
        sc = min(1.0, max_norm / (n + 1e-8)); self.t += 1
        for k in p:
            gk = g[k] * sc
            self.m[k] = 0.9 * self.m[k] + 0.1 * gk; self.v[k] = 0.999 * self.v[k] + 0.001 * gk ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t); vh = self.v[k] / (1 - 0.999 ** self.t)
            p[k] -= (self.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

def ppo_update(p, opt, B, epochs=6, mb=1024, clip=0.2, ent_c=0.005, vf_c=0.5, rng=None):
    N = len(B["A"]); info = {}
    for _ in range(epochs):
        idx = rng.permutation(N)
        for s in range(0, N, mb):
            j = idx[s:s + mb]; x = B["O"][j]; n = len(j)
            h1, h2, logits, mean, v = forward(p, x)
            ml = masked_logits(logits, B["M"][j])
            ml = ml - ml.max(1, keepdims=True); pe = np.exp(ml); pr = pe / pe.sum(1, keepdims=True)
            lpr = np.log(pr + 1e-12)
            at = B["At"][j]; oh = np.zeros_like(pr); oh[np.arange(n), at] = 1.0
            std = np.exp(p["logstd"]); ac = B["Ac"][j]
            z = (ac - mean) / std
            lp = lpr[np.arange(n), at] + (-0.5 * z ** 2 - np.log(std) - 0.9189385).sum(1)
            ratio = np.exp(np.clip(lp - B["LP"][j], -20, 20)); adv = B["A"][j]
            active = ~(((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip)))
            g = (-adv * ratio * active / n)[:, None]
            H = -(pr * lpr).sum(1, keepdims=True)
            dlog = g * (oh - pr) + ent_c / n * pr * (lpr + H)
            dmean = g * z / std
            dlogstd = (g * (z ** 2 - 1)).sum(0) - ent_c * 1.0
            dv = (vf_c * (v - B["Ret"][j]) / n)[:, None]
            gr = {}
            gr["Wp"] = h2.T @ dlog; gr["bp"] = dlog.sum(0)
            gr["Wm"] = h2.T @ dmean; gr["bm"] = dmean.sum(0)
            gr["Wv"] = h2.T @ dv; gr["bv"] = dv.sum(0)
            gr["logstd"] = dlogstd.astype(np.float32)
            dh2 = dlog @ p["Wp"].T + dmean @ p["Wm"].T + dv @ p["Wv"].T
            dz2 = dh2 * (1 - h2 ** 2)
            gr["W2"] = h1.T @ dz2; gr["b2"] = dz2.sum(0)
            dz1 = (dz2 @ p["W2"].T) * (1 - h1 ** 2)
            gr["W1"] = x.T @ dz1; gr["b1"] = dz1.sum(0)
            opt.step(p, {k: v.astype(np.float32) for k, v in gr.items()})
            info = dict(ent=float(H.mean()), vloss=float(((v - B["Ret"][j]) ** 2).mean()))
    return info

# ---------------- evaluation on a split ----------------
def evaluate(p, split="val", n_per_diff=None):
    from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env
    from rescue_run.bench.splits import load_split
    env = DroneRescueTrainingV2Env(split=split); pool = load_split(split)
    if n_per_diff:
        cnt = {}; sel = []
        for s, d in pool:
            if cnt.get(d, 0) < n_per_diff: sel.append((s, d)); cnt[d] = cnt.get(d, 0) + 1
        pool = sel
    out = []
    for s, d in pool:
        obs, _ = env.reset(seed=0, options={"map_seed": s, "difficulty": d}); done = False
        while not done:
            obs, r, te, tr, info = env.step(greedy_action_vector(p, obs)); done = te or tr
        out.append((d, info["training_score"], info["feasible"]))
    J = np.mean([o[1] for o in out]); feas = np.mean([o[2] for o in out])
    by = {d: float(np.mean([o[1] for o in out if o[0] == d])) for d in ("easy", "medium", "hard") if any(o[0] == d for o in out)}
    return float(J), float(feas), by

def save_params(p, path): np.savez(path, **p)

def save_params_atomic(p, path):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **p)
    os.replace(tmp, path)

def save_checkpoint(state, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def load_params(path): z = np.load(path); return {k: z[k].astype(np.float32) for k in z.files}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/a"); ap.add_argument("--minutes", type=float, default=4)
    ap.add_argument("--total-steps", type=int, default=None,
                    help="optional cumulative training-step target when resuming")
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--shape", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=0, help="iterations between val evals (0=only at end)")
    ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fast-sim", action="store_true", help="use the slow official LiDAR code")
    a = ap.parse_args()
    _worker_init(not a.no_fast_sim)
    os.makedirs(a.out, exist_ok=True); ck = os.path.join(a.out, "ckpt.pkl")
    best_path = os.path.join(a.out, "best.npz")
    best_meta_path = os.path.join(a.out, "best.json")
    rng = np.random.default_rng(a.seed)
    if os.path.exists(ck):
        S = pickle.load(open(ck, "rb")); p = S["p"]; opt = S["opt"]; it = S["it"]; hist = S["hist"]; steps = S["steps"]
    else:
        p = init_params((a.hidden, a.hidden), a.seed); opt = Adam(p, a.lr); it = 0; hist = []; steps = 0
    try:
        best_meta = json.load(open(best_meta_path, encoding="utf-8"))
        best_key = (float(best_meta["mean_J"]), -float(best_meta["feasibility"]))
    except (OSError, ValueError, KeyError):
        best_meta = None; best_key = (float("inf"), 0.0)
    pool = None
    if a.workers > 1:
        import multiprocessing as mp
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"  # Windows has no fork
        pool = mp.get_context(method).Pool(a.workers, initializer=_worker_init, initargs=(not a.no_fast_sim,))
    t0 = time.time()
    def within_budget():
        if a.total_steps is not None:
            return steps < a.total_steps
        return time.time() - t0 < a.minutes * 60

    while within_budget():
        per = a.batch // a.workers
        jobs = [(p, per, int(rng.integers(1 << 30)) + it, a.shape, "train") for _ in range(a.workers)]
        res = pool.map(rollout, jobs) if pool else [rollout(jobs[0])]
        Bs = []
        for r in res:
            adv, ret = gae(r["R"], r["V"], r["D"], r["last_v"]); Bs.append((r, adv, ret))
        B = dict(O=np.concatenate([r["O"] for r, _, _ in Bs]), M=np.concatenate([r["M"] for r, _, _ in Bs]),
                 At=np.concatenate([r["At"] for r, _, _ in Bs]), Ac=np.concatenate([r["Ac"] for r, _, _ in Bs]),
                 LP=np.concatenate([r["LP"] for r, _, _ in Bs]), A=np.concatenate([x for _, x, _ in Bs]),
                 Ret=np.concatenate([x for _, _, x in Bs]))
        B["A"] = (B["A"] - B["A"].mean()) / (B["A"].std() + 1e-8)
        inf = ppo_update(p, opt, B, rng=rng); it += 1; steps += len(B["O"])
        st = [s for r, _, _ in Bs for s in r["stats"]]
        if st:
            hist.append((steps, float(np.mean([s[0] for s in st])), float(np.mean([s[1] for s in st]))))
            print(f"it {it} steps {steps} eps {len(st)} trainJ {hist[-1][1]:.3f} feas {hist[-1][2]:.2f} ent {inf['ent']:.2f} std {np.exp(p['logstd']).round(2)}", flush=True)
        if a.eval_every and it % a.eval_every == 0 and (a.total_steps is not None or time.time() - t0 < a.minutes * 60):
            mean_j, feasibility, by_difficulty = evaluate(p, "val", 3)
            print("  VAL", (mean_j, feasibility, by_difficulty), flush=True)
            candidate_key = (mean_j, -feasibility)
            if candidate_key < best_key:
                best_key = candidate_key
                best_meta = dict(mean_J=mean_j, feasibility=feasibility,
                                 by_difficulty=by_difficulty, iteration=it, steps=steps)
                save_params_atomic(p, best_path)
                tmp_meta = best_meta_path + ".tmp"
                with open(tmp_meta, "w", encoding="utf-8") as f:
                    json.dump(best_meta, f, indent=2, sort_keys=True)
                    f.flush(); os.fsync(f.fileno())
                os.replace(tmp_meta, best_meta_path)
                print("  saved new best validation checkpoint", best_meta, flush=True)
        save_checkpoint(dict(p=p, opt=opt, it=it, hist=hist, steps=steps), ck)
        save_params_atomic(p, os.path.join(a.out, "latest.npz"))
    save_checkpoint(dict(p=p, opt=opt, it=it, hist=hist, steps=steps), ck)
    save_params_atomic(p, os.path.join(a.out, "latest.npz"))
    print("saved", it, steps)
if __name__ == "__main__":
    main()
