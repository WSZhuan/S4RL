# agents/s4c_sac_agent.py
"""
S4CSACAgent: SAC agent that uses the project's S4Encoder from models/s4.py.
This agent *only* targets S4Encoder. If S4Encoder is missing or
cannot be instantiated with common signatures, construction fails with helpful diagnostics.
"""

import copy
import math
import traceback
import torch
import torch.nn as nn
import torch.optim as optim
import importlib

from utils.replay_buffer import ReplayBuffer
from agents.ssmrl_base_agent import SSMRLBaseAgent
from models.sac_networks import ActorNetwork, CriticNetwork


def _try_import_s4class():
    """Return S4Encoder class or None."""
    try:
        mod = importlib.import_module("models.s4")
        if hasattr(mod, "S4Encoder"):
            return getattr(mod, "S4Encoder")
    except Exception:
        return None
    return None


def _instantiate_s4(cls, seq_len, config, input_dim, device):
    """
    Try multiple reasonable constructor signatures for S4Encoder.
    Returns instance or raises RuntimeError with details.
    """
    attempts = []
    last_exc = None

    # common signatures to try (ordered)
    factories = [
        # factory-compatible: (input_dim, seq_len, config, device)
        lambda: cls(input_dim=input_dim, seq_len=seq_len, config=config, device=device),
        # factory-compatible variant without device
        lambda: cls(input_dim=input_dim, seq_len=seq_len, config=config),
        # signature: (seq_len, config)
        lambda: cls(seq_len=seq_len, config={**config, "input_dim": input_dim}),
        # signature: (input_dim, embed_dim, ...)
        lambda: cls(input_dim, int(config.get("embed_dim", input_dim)), int(config.get("num_layers", 1))),
        # signature: (input_dim, embed_dim)
        lambda: cls(input_dim, int(config.get("embed_dim", input_dim))),
        # signature: (config) - less likely
        lambda: cls(config=config),
        # fallback: try default ctor
        lambda: cls(),
    ]

    for idx, fn in enumerate(factories):
        try:
            inst = fn()
            try:
                inst.to(device)
            except Exception:
                # not fatal; continue with instance
                pass
            return inst
        except Exception as e:
            tb = traceback.format_exc()
            attempts.append((idx, str(e), tb))
            last_exc = e

    # Build diagnostic message
    msg = ["Failed to instantiate S4Encoder with tried signatures. Attempts (idx, err):"]
    for a in attempts:
        msg.append(f" - attempt {a[0]}: {a[1]}")
    raise RuntimeError("\n".join(msg)) from last_exc


class S4SACAgent(SSMRLBaseAgent):
    """
    SAC agent using S4Encoder from models/s4.py.

    Constructor signature:
        S4SACAgent(obs_dim, act_dim, seq_len, config, device=torch.device('cpu'), env_fn=None)
    """

    def __init__(self, obs_dim, act_dim, seq_len, config, device=torch.device('cpu'), env_fn=None):
        # Prepare encoder config
        encoder_cfg = dict(config)
        encoder_cfg.setdefault("input_dim", obs_dim)
        encoder_cfg.setdefault("embed_dim", int(config.get("embed_dim", obs_dim)))
        encoder_cfg.setdefault("ssm_hidden", int(config.get("ssm_hidden", 64)))
        encoder_cfg.setdefault("ssm_layers", int(config.get("ssm_layers", 2)))
        encoder_cfg.setdefault("s4_rank", int(config.get("s4_rank", 8)))
        encoder_cfg.setdefault("clamp_diagonal", float(config.get("clamp_diagonal", 0.98)))

        # Import S4Encoder class
        S4Cls = _try_import_s4class()
        if S4Cls is None:
            raise ImportError(
                "models.s4.S4Encoder not found. Please ensure models/s4.py exists and defines S4Encoder.")

        # Instantiate S4Encoder (robust attempts)
        try:
            self.encoder = _instantiate_s4(S4Cls, seq_len=seq_len, config=encoder_cfg, input_dim=obs_dim, device=device)
        except Exception as e:
            raise RuntimeError(f"Could not instantiate S4Encoder: {e}")

        # Move encoder to device
        self.encoder = self.encoder.to(device)

        # Replay buffer
        buffer = ReplayBuffer(max_size=int(config.get("buffer_size", 1e6)))

        # Initialize base class
        super().__init__(encoder=self.encoder,
                         replay_buffer=buffer,
                         batch_size=int(config.get("batch_size", 256)),
                         device=device)

        # SAC hyperparams
        self.gamma = float(config.get("gamma", 0.99))
        self.tau = float(config.get("tau", 0.005))
        self.device = device
        self.total_it = 0

        # Determine embed_dim (prefer config, else encoder attribute)
        embed_dim = int(config.get("embed_dim", getattr(self.encoder, "embed_dim", obs_dim)))
        # attempt to coerce if encoder provides attribute as tensor/callable
        try:
            if hasattr(self.encoder, "embed_dim"):
                eattr = getattr(self.encoder, "embed_dim")
                if isinstance(eattr, int):
                    embed_dim = int(eattr)
                else:
                    try:
                        embed_dim = int(eattr)
                    except Exception:
                        pass
        except Exception:
            pass

        # Actor & critics
        self.actor = ActorNetwork(embed_dim, act_dim, config).to(device)
        self.critic = CriticNetwork(embed_dim, act_dim, config).to(device)
        # targets are copied
        self.critic_target = copy.deepcopy(self.critic).to(device)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        # learnable log_alpha (always)
        init_alpha = float(config.get("alpha", 0.2))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(init_alpha), device=device, dtype=torch.float32))

        # target entropy (default -action_dim)
        self.target_entropy = float(config.get("target_entropy", -float(act_dim)))

        # optimizers:
        lr = float(config.get("lr", 3e-4))
        # Critic optimizer updates critic + encoder
        critic_params = list(self.critic.parameters()) + list(self.encoder.parameters())
        self.critic_opt = optim.Adam(critic_params, lr=lr)
        # Actor optimizer updates actor only
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        # Alpha optimizer (optimize log_alpha)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=lr)

        # move modules to device (redundant but safe)
        self.encoder.to(device)
        self.actor.to(device)
        self.critic.to(device)

        # Informational prints
        print(f"[S4CSACAgent] 架构确认:")
        print(f"  - Using S4Encoder from models/s4.py")
        print(f"  - embed_dim: {embed_dim}")
        print(f"  - SAC networks input dim: {embed_dim}")
        print(f"  - Learnable log_alpha (init alpha={init_alpha}), target_entropy={self.target_entropy}")

        # verify
        self._verify_modules_used()

    def _verify_modules_used(self):
        info = self.get_network_info()
        print(f"[S4CSACAgent] 模块验证:")
        print(f"  ✅ S4 params : {info['encoder_params']}")
        print(f"  ✅ Actor params   : {info['actor_params']}")
        print(f"  ✅ Critic params  : {info['critic_params']}")
        print(f"  ✅ Total params   : {info['total_params']}")
        print(f"  ✅ SAC超参数: gamma={self.gamma}, tau={self.tau}")

        assert hasattr(self, "encoder"), "缺少 encoder 模块"
        assert hasattr(self, "actor"), "缺少 actor 模块"
        assert hasattr(self, "critic"), "缺少 critic 模块"
        print("  ✅ 所有模块检查通过")

    def _actor_action(self, state, deterministic=False):
        """
        Given encoder output 'state' [B, embed_dim], return action tensor [B, act_dim].

        For SAC, the actor returns stochastic actions by default.
        When deterministic=True, return tanh(mu).
        """
        if not torch.is_tensor(state):
            state = torch.tensor(state, dtype=torch.float32, device=self.device)
        else:
            state = state.to(self.device)

        with torch.no_grad():
            if deterministic:
                # forward to get mu, then tanh
                mu, log_std = self.actor(state)
                return torch.tanh(mu)
            else:
                a, logp = self.actor.sample(state)
                return a

    def _update_critics(self, st, ac, rew, st2, done):
        """
        st, st2: raw sequences [B, seq_len, obs_dim] (torch tensors on device)
        ac: actions [B, act_dim]
        """
        # encode (fresh graph so encoder grads flow into critic optimizer)
        st_enc = self.encoder(st)  # [B, embed_dim]
        st2_enc = self.encoder(st2)  # [B, embed_dim]

        with torch.no_grad():
            # next action and logp (stochastic sample from actor)
            a2, logp_a2 = self.actor.sample(st2_enc)
            # target Q
            q1_t, q2_t = self.critic_target(st2_enc, a2)
            q_targ = torch.min(q1_t, q2_t) - torch.exp(self.log_alpha) * logp_a2
            y = rew + self.gamma * (1 - done) * q_targ

        # current Qs
        q1, q2 = self.critic(st_enc, ac)
        loss_q1 = 0.5 * ((q1 - y).pow(2).mean())
        loss_q2 = 0.5 * ((q2 - y).pow(2).mean())
        loss = loss_q1 + loss_q2

        self.critic_opt.zero_grad()
        loss.backward()
        self.critic_opt.step()
        return float(loss.item())

    def _update_actor(self, st):
        """
        st: raw sequences [B, seq_len, obs_dim]
        Actor update uses detached encoder outputs (encoder updated via critic only).
        Also update log_alpha (learnable) to match target entropy.
        """
        self.total_it += 1
        actor_loss_val = 0.0

        # encode and detach encoder for actor step
        st_enc = self.encoder(st).detach()  # [B, embed_dim]

        # sample actions and logp
        a_pred, logp = self.actor.sample(st_enc)
        # Q estimates (current critics)
        q1_val, q2_val = self.critic(st_enc, a_pred)
        q_val = torch.min(q1_val, q2_val)

        # actor objective: maximize Q - alpha * logp => minimize alpha*logp - Q
        alpha = torch.exp(self.log_alpha)
        actor_loss = (alpha * logp - q_val).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        actor_loss_val = float(actor_loss.item())

        # update alpha (log alpha) to match target entropy
        # loss = - log_alpha * (logp + target_entropy)
        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # soft-update critic targets
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return actor_loss_val

    def get_network_info(self):
        def _count(m):
            return sum(p.numel() for p in m.parameters())

        return {
            "encoder_params": _count(self.encoder),
            "actor_params": _count(self.actor),
            "critic_params": _count(self.critic),
            "total_params": _count(self.encoder) + _count(self.actor) + _count(self.critic),
        }