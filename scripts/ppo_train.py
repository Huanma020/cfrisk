"""A59: train a PPO expert for a ManiSkill task that has no released pd_ee_delta_pose checkpoint (new tasks for the
gain-correction study). Follows the ManiSkill PPO baseline (state obs, GPU simulation, partial resets); the actor
(3x256 tanh, 7-D mean) is saved in the format data/collect.py loads:
  /var/tmp/cfrisk/maniskill/demos/<env>/rl/ppo_pd_ee_delta_pose_ckpt.pt   (keys actor_mean.*, actor_logstd, critic.*)
Usage: python scripts/ppo_train.py --env PlaceSphere-v1 --steps 20000000"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, gymnasium as gym
import mani_skill.envs  # noqa
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
ap = argparse.ArgumentParser(); ap.add_argument("--env", required=True); ap.add_argument("--steps", type=int, default=20_000_000); ap.add_argument("--num_envs", type=int, default=1024)
ap.add_argument("--num_steps", type=int, default=50); ap.add_argument("--ep_len", type=int, default=50); ap.add_argument("--gamma", type=float, default=0.8); ap.add_argument("--lam", type=float, default=0.9)
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--mb", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="/var/tmp/cfrisk/maniskill/demos"); a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); dev = torch.device("cuda")
env = gym.make(a.env, num_envs=a.num_envs, obs_mode="state", control_mode="pd_ee_delta_pose", sim_backend="physx_cuda", render_mode=None, max_episode_steps=a.ep_len)
env = ManiSkillVectorEnv(env, a.num_envs, ignore_terminations=False, record_metrics=True)
od, ad = env.single_observation_space.shape[0], env.single_action_space.shape[0]; assert ad == 7, ad
def L(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o); nn.init.orthogonal_(l.weight, std); nn.init.constant_(l.bias, 0); return l
class Agent(nn.Module):
    def __init__(s):
        super().__init__()
        s.critic = nn.Sequential(L(od, 256), nn.Tanh(), L(256, 256), nn.Tanh(), L(256, 256), nn.Tanh(), L(256, 1))
        s.actor_mean = nn.Sequential(L(od, 256), nn.Tanh(), L(256, 256), nn.Tanh(), L(256, 256), nn.Tanh(), L(256, ad, 0.01 * np.sqrt(2)))
        s.actor_logstd = nn.Parameter(torch.ones(1, ad) * -0.5)
    def dist(s, x): return torch.distributions.Normal(s.actor_mean(x), s.actor_logstd.expand(len(x), ad).exp())
ag = Agent().to(dev); opt = torch.optim.Adam(ag.parameters(), lr=a.lr, eps=1e-5)
N, T = a.num_envs, a.num_steps; B = N * T; obs, _ = env.reset(seed=a.seed); done = torch.zeros(N, device=dev); t0 = time.time(); it = 0; best = -1
O = torch.zeros(T, N, od, device=dev); A = torch.zeros(T, N, ad, device=dev); LP = torch.zeros(T, N, device=dev); RW = torch.zeros(T, N, device=dev); DN = torch.zeros(T, N, device=dev); V = torch.zeros(T, N, device=dev)
while it * B < a.steps:
    it += 1; succ = []; fin_v = torch.zeros(T, N, device=dev)
    for t in range(T):
        O[t] = obs; DN[t] = done
        with torch.no_grad():
            d = ag.dist(obs); act = d.sample(); LP[t] = d.log_prob(act).sum(1); V[t] = ag.critic(obs)[:, 0]
        A[t] = act; obs, r, term, trunc, info = env.step(torch.clamp(act, -1, 1)); done = (term | trunc).float(); RW[t] = r
        if "final_info" in info:
            m = info["_final_info"]; succ.append(info["final_info"]["episode"]["success_once"][m].float())
            with torch.no_grad(): fin_v[t, m] = ag.critic(info["final_observation"][m])[:, 0]
    with torch.no_grad():
        nv = ag.critic(obs)[:, 0]; adv = torch.zeros_like(RW); last = 0
        for t in reversed(range(T)):
            nxt_v = nv if t == T - 1 else V[t + 1]; nd = 1 - (done if t == T - 1 else DN[t + 1])
            real_next = nd * nxt_v + fin_v[t]                      # bootstrap through time-limit resets
            delta = RW[t] + a.gamma * real_next - V[t]; adv[t] = last = delta + a.gamma * a.lam * nd * last
        ret = adv + V
    bo, ba, bl, badv, bret = O.reshape(B, od), A.reshape(B, ad), LP.reshape(B), adv.reshape(B), ret.reshape(B)
    for ep in range(a.epochs):
        perm = torch.randperm(B, device=dev); kl = 0
        for mb in perm.chunk(a.mb):
            d = ag.dist(bo[mb]); lp = d.log_prob(ba[mb]).sum(1); ratio = (lp - bl[mb]).exp(); ad_ = (badv[mb] - badv[mb].mean()) / (badv[mb].std() + 1e-8)
            pg = torch.max(-ad_ * ratio, -ad_ * ratio.clamp(0.8, 1.2)).mean(); vl = 0.5 * ((ag.critic(bo[mb])[:, 0] - bret[mb]) ** 2).mean()
            loss = pg + 0.5 * vl; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ag.parameters(), 0.5); opt.step(); kl = (bl[mb] - lp).mean().item()
        if kl > 0.1: break
    sr = torch.cat(succ).mean().item() if succ else float("nan")
    if it % 10 == 0 or it * B >= a.steps:
        print(f"{a.env} it {it} steps {it * B / 1e6:.1f}M success_once {sr:.3f} ret {RW.sum(0).mean().item():.2f} {time.time() - t0:.0f}s", flush=True)
        if succ and sr >= best:
            best = sr; d = f"{a.out}/{a.env}/rl"; os.makedirs(d, exist_ok=True); torch.save(ag.state_dict(), f"{d}/ppo_pd_ee_delta_pose_ckpt.pt")
print(json.dumps(dict(exp="ppo_train", env=a.env, steps=it * B, best_success_once=best, wall_s=time.time() - t0, args=vars(a))))
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/ppo_train.jsonl"), "a").write(json.dumps(dict(exp="ppo_train", env=a.env, steps=it * B, best_success_once=best, wall_s=time.time() - t0, args=vars(a))) + "\n")
