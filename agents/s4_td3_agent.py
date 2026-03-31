# agents/s4_td3_agent.py
"""
S4TD3Agent: TD3 agent that uses the project's S4Encoder (models/s4_encoder.S4Encoder).
This agent *only* targets S4Encoder. If S4Encoder is missing or cannot be instantiated
with common signatures, construction fails with helpful diagnostics.
"""

import copy
import traceback
import torch
import torch.optim as optim
import importlib

from utils.replay_buffer import ReplayBuffer
from agents.ssmrl_base_agent import SSMRLBaseAgent
from models.td3_networks import ActorNetwork as TD3Actor, CriticNetwork as TD3Critic


def _try_import_s4class():
    """Return S4Encoder class or None."""
    try:
        mod = importlib.import_module("models.s4_encoder")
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


class S4TD3Agent(SSMRLBaseAgent):
    """
    TD3 agent using S4Encoder.

    Constructor signature:
        S4TD3Agent(obs_dim, act_dim, seq_len, config, device=torch.device('cpu'), env_fn=None)
    """

    def __init__(self, obs_dim, act_dim, seq_len, config, device=torch.device('cpu'), env_fn=None):
        # Prepare encoder config
        encoder_cfg = dict(config)
        encoder_cfg.setdefault("input_dim", obs_dim)
        encoder_cfg.setdefault("embed_dim", int(config.get("embed_dim", obs_dim)))

        # Import S4Encoder class
        S4Cls = _try_import_s4class()
        if S4Cls is None:
            raise ImportError("models.s4_encoder.S4Encoder not found. Please ensure models/s4_encoder.py exists and defines S4Encoder.")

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

        # TD3 hyperparams
        self.gamma = float(config.get("gamma", 0.99))
        # support both 'tau' and 'polyak' naming
        if "tau" in config:
            self.tau = float(config.get("tau", 0.005))
        else:
            polyak = float(config.get("polyak", config.get("polyak", 0.995)))
            self.tau = float(1.0 - polyak)
        self.policy_noise = float(config.get("policy_noise", 0.2))
        self.noise_clip = float(config.get("noise_clip", 0.5))
        self.policy_delay = int(config.get("policy_delay", 2))
        self.total_it = 0
        self.device = device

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
        self.actor = TD3Actor(embed_dim, act_dim, config).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        for p in self.actor_target.parameters():
            p.requires_grad = False

        self.critic = TD3Critic(embed_dim, act_dim, config).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        # Optimizers
        lr = float(config.get("lr", 3e-4))
        # Critic optimizer updates critic + encoder
        self.critic_opt = optim.Adam(list(self.critic.parameters()) + list(self.encoder.parameters()), lr=lr)
        # Actor optimizer updates actor only
        self.actor_opt = optim.Adam(list(self.actor.parameters()), lr=lr)

        # Informational prints
        print(f"[S4TD3Agent] 架构确认:")
        print(f"  - Using S4Encoder from models/s4_encoder.py")
        print(f"  - embed_dim: {embed_dim}")
        print(f"  - TD3 networks input dim: {embed_dim}")

        # verify
        self._verify_modules_used()

    def _verify_modules_used(self):
        info = self.get_network_info()
        print(f"[S4TD3Agent] 模块验证:")
        print(f"  ✅ Encoder params : {info['encoder_params']}")
        print(f"  ✅ Actor params   : {info['actor_params']}")
        print(f"  ✅ Critic params  : {info['critic_params']}")
        print(f"  ✅ Total params   : {info['total_params']}")
        print(f"  ✅ TD3超参数: gamma={self.gamma}, tau={self.tau}, policy_delay={self.policy_delay}")

        assert hasattr(self, "encoder"), "缺少 encoder 模块"
        assert hasattr(self, "actor"), "缺少 actor 模块"
        assert hasattr(self, "critic"), "缺少 critic 模块"
        print("  ✅ 所有模块检查通过")

    def _actor_action(self, state, deterministic=False):
        """
        Given encoder output 'state' [B, embed_dim], return action tensor [B, act_dim].
        We follow TD3 convention: return tanh(mu).
        """
        mu = self.actor(state)
        return torch.tanh(mu)

    def _update_critics(self, st, ac, rew, st2, done):
        """
        st, st2: raw sequences [B, seq_len, obs_dim] (torch tensors on device)
        ac: actions [B, act_dim]
        """
        # encode (fresh graph so encoder grads flow to critic optimizer)
        st_enc = self.encoder(st)
        st2_enc = self.encoder(st2)

        with torch.no_grad():
            # target smoothing
            noise = (torch.randn_like(ac) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            a2 = (self.actor_target(st2_enc) + noise).clamp(-1, 1)

            q1_t, q2_t = self.critic_target(st2_enc, a2)
            q_targ = torch.min(q1_t, q2_t)
            y = rew + self.gamma * (1 - done) * q_targ

        q1, q2 = self.critic(st_enc, ac)
        loss = 0.5 * ((q1 - y).pow(2).mean() + (q2 - y).pow(2).mean())

        self.critic_opt.zero_grad()
        loss.backward()
        self.critic_opt.step()
        return float(loss.item())

    def _update_actor(self, st):
        """
        st: raw sequences [B, seq_len, obs_dim]
        Actor update is delayed by policy_delay. encoder is frozen for actor update.
        """
        self.total_it += 1
        actor_loss_val = 0.0

        st_enc = self.encoder(st)  # [B, embed_dim]

        if self.total_it % self.policy_delay == 0:
            st_for_actor = st_enc.detach()  # freeze encoder for actor step

            a_pred = self.actor(st_for_actor)
            a_tanh = torch.tanh(a_pred)
            q1_val, _ = self.critic(st_for_actor, a_tanh)
            actor_loss = - q1_val.mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            actor_loss_val = float(actor_loss.item())

            # soft update targets
            for p, p_t in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_t.data.copy_(self.tau * p.data + (1 - self.tau) * p_t.data)
            for p, p_t in zip(self.actor.parameters(), self.actor_target.parameters()):
                p_t.data.copy_(self.tau * p.data + (1 - self.tau) * p_t.data)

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
