"""Weight-space search over the trained heads: no new training, only combinations of the saved weights.

The 'post' stage learned agent decisions (agent 51% -> 92%) but forgot part of the hard-negative Q&A skill
(tricky 66.3% -> 64.0%). This script looks for weights that keep the agent gain and win the Q&A skill back:

    1. interpolation   W = mid + t * (post - mid), with a separate t for the state head and the action head
                       (t = 0 is 'mid', t = 1 is 'post', t > 1 pushes further in the 'post' direction)
    2. residual scale  multiply the head's correction (the 'out' layer) by alpha: < 1 = closer to raw Qwen
    3. low rank        keep only the r strongest directions of the 'post - mid' change in every matrix
    4. temperature     the scale only changes the losses (accuracies are argmax, so they ignore it)

To avoid fooling ourselves, the held-out pairs are split BY DOCUMENT / RECORDING into two halves:
    tune   every candidate is scored here and the best one is picked here
    check  the picked weights are scored here once, next to 'mid' and 'post', as the honest result
The Q&A 'tune' / 'check' halves use the held-out pairs that 4_train.py never looked at (it only uses the first 2048).

Score that is maximised: the mean of Q&A, tricky Q&A and agent accuracy.

Run:
    python weight_search.py            # writes data/heads_tuned.pt and data/weight_search_report.json
"""
import importlib
import itertools
import json
import math
import os
import time

import numpy as np
import torch

import clm

train = importlib.import_module("4_train")
torch.manual_seed(0)
torch.set_num_threads(os.cpu_count() or 1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"            # only small matrix products: the CPU is fine here
OUT_PATH = os.path.join(clm.DATA_DIR, "heads_tuned.pt")
REPORT_PATH = os.path.join(clm.DATA_DIR, "weight_search_report.json")
EVAL_SIZE = 2048                                                    # pairs per half (same size as 4_train.py's test)
KEYS = ("qa_acc", "tricky_acc", "agent_acc")


def split_by_group(indices, groups, seed):
    """Split held-out indices into two halves with no document / recording in both."""
    g = groups[indices]
    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    half = set(rng.permutation(uniq)[: len(uniq) // 2].tolist())
    in_a = np.array([x in half for x in g])
    return indices[in_a], indices[~in_a]


def make_splits(D):
    qa_val = np.load(clm.emb_path("qa"))["is_val"]
    ag_val = np.load(clm.emb_path("agent"))["is_val"]
    qa_g, ag_g = D["qa_g"].cpu().numpy(), D["agent_g"].cpu().numpy()
    qa_unseen = np.flatnonzero(qa_val)[train.MAX_VAL:]               # 4_train.py never evaluated on these
    qa_a, qa_b = split_by_group(qa_unseen, qa_g, seed=1)
    ag_a, ag_b = split_by_group(np.flatnonzero(ag_val), ag_g, seed=2)
    t = lambda x: torch.from_numpy(x[:EVAL_SIZE]).to(DEVICE)
    return {"tune": (t(qa_a), t(ag_a)), "check": (t(qa_b), t(ag_b)),
            "standard": (D["qa_val"], D["agent_val"])}                # the exact test set 4_train.py reports


def heads_from(state_sd, action_sd):
    in_dim = state_sd["layer1.weight"].shape[1]
    sh, ah = clm.Head(in_dim).to(DEVICE), clm.Head(in_dim).to(DEVICE)
    sh.load_state_dict(state_sd)
    ah.load_state_dict(action_sd)
    return sh.eval(), ah.eval()


def score(D, split, state_sd, action_sd, scale):
    D = dict(D)
    D["qa_val"], D["agent_val"] = split
    m = train.evaluate(*heads_from(state_sd, action_sd), torch.tensor(scale, device=DEVICE), D)
    m["mean_acc"] = float(np.mean([m[k] for k in KEYS]))
    return m


# ---------------------------------- weight edits ----------------------------------
def lerp(a, b, t):
    return {k: a[k] + t * (b[k] - a[k]) for k in a}


def scale_residual(sd, alpha):
    out = dict(sd)
    out["out.weight"], out["out.bias"] = sd["out.weight"] * alpha, sd["out.bias"] * alpha
    return out


def low_rank_delta(base, target, t, rank):
    """base + t * (target - base), with every matrix change cut to its `rank` strongest directions."""
    out = {}
    for k in base:
        delta = target[k] - base[k]
        if delta.ndim == 2:
            u, s, vh = torch.linalg.svd(delta, full_matrices=False)
            delta = (u[:, :rank] * s[:rank]) @ vh[:rank]
        out[k] = base[k] + t * delta
    return out


def main():
    t0 = time.time()
    D = train.load_data(DEVICE)
    splits = make_splits(D)
    ck = {s: torch.load(clm.ckpt_path(s), map_location=DEVICE, weights_only=True) for s in ("pre", "mid", "post")}
    mid, post = ck["mid"], ck["post"]
    scale = float(post["log_scale"].exp().clamp(max=100.0))
    tried = []

    def run(name, state_sd, action_sd, s=scale):
        m = score(D, splits["tune"], state_sd, action_sd, s)
        tried.append({"name": name, **{k: round(m[k], 4) for k in ("mean_acc", *KEYS, "state_cos")}})
        print(f"  {name:42s} mean {m['mean_acc']:.4f} | Q&A {m['qa_acc']:.4f} tricky {m['tricky_acc']:.4f} "
              f"agent {m['agent_acc']:.4f}  ({time.time() - t0:5.0f}s)", flush=True)
        return m["mean_acc"]

    print("\n== baselines (tune half) ==")
    for s in ("pre", "mid", "post"):
        run(s, ck[s]["state_head"], ck[s]["action_head"])

    print("\n== 1. interpolation mid -> post, coarse grid (t_state, t_action) ==")
    best = (-1, None)
    coarse = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
    for ts, ta in itertools.product(coarse, coarse):
        v = run(f"lerp ts={ts:.2f} ta={ta:.2f}", lerp(mid["state_head"], post["state_head"], ts),
                lerp(mid["action_head"], post["action_head"], ta))
        best = max(best, (v, (ts, ta)))
    print("\n== 1b. refine around the best ==")
    cts, cta = best[1]
    for ts, ta in itertools.product((cts - 0.1, cts, cts + 0.1), (cta - 0.1, cta, cta + 0.1)):
        if (ts, ta) == (cts, cta) or ts < -0.05 or ta < -0.05:
            continue
        v = run(f"lerp ts={ts:.2f} ta={ta:.2f}", lerp(mid["state_head"], post["state_head"], ts),
                lerp(mid["action_head"], post["action_head"], ta))
        best = max(best, (v, (ts, ta)))
    ts, ta = best[1]
    best_state = lerp(mid["state_head"], post["state_head"], ts)
    best_action = lerp(mid["action_head"], post["action_head"], ta)
    recipe = {"interpolation": {"t_state": round(ts, 3), "t_action": round(ta, 3)}}
    best_val = best[0]

    print("\n== 2. residual scale on top of the best interpolation ==")
    best_alpha = (1.0, 1.0)
    for a_s, a_a in itertools.product((0.85, 1.0, 1.15), (0.85, 1.0, 1.15)):
        if (a_s, a_a) == (1.0, 1.0):
            continue
        v = run(f"alpha_s={a_s} alpha_a={a_a}", scale_residual(best_state, a_s), scale_residual(best_action, a_a))
        if v > best_val + 1e-4:
            best_val, best_alpha = v, (a_s, a_a)
    if best_alpha != (1.0, 1.0):
        best_state, best_action = scale_residual(best_state, best_alpha[0]), scale_residual(best_action, best_alpha[1])
    recipe["residual_scale"] = {"alpha_state": best_alpha[0], "alpha_action": best_alpha[1]}

    print("\n== 3. low-rank version of the 'post - mid' change ==")
    recipe["low_rank"] = None
    for rank in (16, 64, 256):
        s_sd = scale_residual(low_rank_delta(mid["state_head"], post["state_head"], ts, rank), best_alpha[0])
        a_sd = scale_residual(low_rank_delta(mid["action_head"], post["action_head"], ta, rank), best_alpha[1])
        v = run(f"rank {rank}", s_sd, a_sd)
        if v > best_val + 1e-4:
            best_val, best_state, best_action, recipe["low_rank"] = v, s_sd, a_sd, rank

    print("\n== 4. temperature (only affects the losses) ==")
    best_scale, best_loss = scale, float("inf")
    for s in (10, 14, 20, 28.29, 40, 56, 80, 100):
        m = score(D, splits["tune"], best_state, best_action, s)
        loss = (m["tricky_loss"] + m["agent_loss"]) / 2
        print(f"  scale {s:6.2f}  tricky_loss {m['tricky_loss']:.4f}  agent_loss {m['agent_loss']:.4f}")
        if loss < best_loss:
            best_scale, best_loss = s, loss
    recipe["scale"] = best_scale

    print("\n== RESULT on the CHECK half (never used for choosing) and on 4_train.py's standard test set ==")
    final = {}
    candidates = {"mid": (mid["state_head"], mid["action_head"], scale),
                  "post": (post["state_head"], post["action_head"], scale),
                  "tuned": (best_state, best_action, best_scale)}
    for split in ("check", "standard"):
        final[split] = {}
        for name, (s_sd, a_sd, sc) in candidates.items():
            m = score(D, splits[split], s_sd, a_sd, sc)
            final[split][name] = {k: round(v, 4) for k, v in m.items()}
            print(f"  {split:8s} {name:6s} Q&A {m['qa_acc']:.2%}  tricky {m['tricky_acc']:.2%}  agent {m['agent_acc']:.2%}  "
                  f"mean {m['mean_acc']:.2%}  state-cos {m['state_cos']:.3f}")

    log_scale = torch.tensor(math.log(best_scale))
    torch.save({"state_head": {k: v.cpu().contiguous() for k, v in best_state.items()},
                "action_head": {k: v.cpu().contiguous() for k, v in best_action.items()},
                "log_scale": log_scale, "in_dim": post["in_dim"], "width": post["width"], "arch": post["arch"],
                "model_name": post["model_name"], "recipe": post["recipe"], "stage": "tuned",
                "metrics": final["standard"]["tuned"], "weight_space_recipe": recipe}, OUT_PATH)
    with open(REPORT_PATH, "w") as f:
        json.dump({"recipe": recipe, "final": final, "tried_on_tune_half": tried}, f, indent=1)
    print(f"\nRecipe: {json.dumps(recipe)}")
    print(f"Saved {OUT_PATH} and {REPORT_PATH} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
