# agents/ablation.py
import copy
import traceback
import types
import torch
import torch.nn as nn
import torch.optim as optim
import importlib
import math

from utils.replay_buffer import ReplayBuffer
from agents.ssmrl_base_agent import SSMRLBaseAgent
from models.sac_networks import ActorNetwork, CriticNetwork


# Helper: try import S4Encoder and hippo init if available
def _try_import_s4class():
    try:
        mod = importlib.import_module("models.s4_encoder")
        S4Cls = getattr(mod, "S4Encoder", None)
        hippo_init = getattr(mod, "hippo_diag_init", None)
        return S4Cls, hippo_init
    except Exception:
        return None, None


def _instantiate_s4(cls, seq_len, config, input_dim, device):
    """
    Try multiple reasonable constructor signatures for S4Encoder.
    Returns instance or raises RuntimeError with details.
    """
    attempts = []
    last_exc = None

    factories = [
        lambda: cls(input_dim=input_dim, seq_len=seq_len, config=config, device=device),
        lambda: cls(input_dim=input_dim, seq_len=seq_len, config=config),
        lambda: cls(seq_len=seq_len, config={**config, "input_dim": input_dim}),
        lambda: cls(input_dim, int(config.get("embed_dim", input_dim)), int(config.get("num_layers", 1))),
        lambda: cls(input_dim, int(config.get("embed_dim", input_dim))),
        lambda: cls(config=config),
        lambda: cls(),
    ]

    for idx, fn in enumerate(factories):
        try:
            inst = fn()
            try:
                inst.to(device)
            except Exception:
                pass
            return inst
        except Exception as e:
            tb = traceback.format_exc()
            attempts.append((idx, str(e), tb))
            last_exc = e

    msg = ["Failed to instantiate S4Encoder with tried signatures. Attempts (idx, err):"]
    for a in attempts:
        msg.append(f" - attempt {a[0]}: {a[1]}")
    raise RuntimeError("\n".join(msg)) from last_exc


class AblationS4SACAgent(SSMRLBaseAgent):
    """
    Ablation SAC agent that uses the project's S4Encoder and supports
    controlled ablations:
      - init_scheme: "hippo" | "random_neg" | "zero" | "positive"

    Constructor signature:
        AblationS4SACAgent(obs_dim, act_dim, seq_len, config, device=torch.device('cpu'), env_fn=None)
    Required config keys (in addition to SAC hyperparams):
        'init_scheme' (str): one of above
        'init_c' (float): upper bound of |lambda| sampling (default 1.0)
        'init_eps' (float): lower bound / epsilon (default 1e-3)

    """

    def __init__(self, obs_dim, act_dim, seq_len, config, device=torch.device('cpu'), env_fn=None):
        cfg = dict(config or {})
        encoder_cfg = dict(cfg)
        encoder_cfg.setdefault("input_dim", obs_dim)
        encoder_cfg.setdefault("embed_dim", int(cfg.get("embed_dim", obs_dim)))

        # ablation-specific params
        init_scheme = str(cfg.get("init_scheme", "hippo")).lower()
        init_c = float(cfg.get("init_c", 1.0))
        init_eps = float(cfg.get("init_eps", 1e-3))

        # import S4 class
        S4Cls, hippo_init = _try_import_s4class()
        if S4Cls is None:
            raise ImportError("models.s4_encoder.S4Encoder not found. Please ensure it exists.")

        # instantiate encoder robustly
        try:
            self.encoder = _instantiate_s4(S4Cls, seq_len=seq_len, config=encoder_cfg, input_dim=obs_dim, device=device)
        except Exception as e:
            raise RuntimeError(f"Could not instantiate S4Encoder: {e}")

        self.device = device
        self.encoder = self.encoder.to(device)

        # Apply ablation modifications (init / structure)
        self._apply_ablation_to_encoder(
            init_scheme=init_scheme,
            init_c=init_c,
            init_eps=init_eps,
            hippo_init_fn=hippo_init,
            device=device
        )

        # Replay buffer
        buffer = ReplayBuffer(max_size=int(cfg.get("buffer_size", 1e6)))

        # Initialize base class
        super().__init__(encoder=self.encoder,
                         replay_buffer=buffer,
                         batch_size=int(cfg.get("batch_size", 256)),
                         device=device)

        # SAC hyperparams
        self.gamma = float(cfg.get("gamma", 0.99))
        self.tau = float(cfg.get("tau", 0.005))
        self.total_it = 0

        # 熵温度系数
        init_alpha = float(cfg.get("alpha", 0.2))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(init_alpha), device=device, dtype=torch.float32))

        # 目标熵
        self.target_entropy = float(cfg.get("target_entropy", -float(act_dim)))

        embed_dim = int(encoder_cfg.get("embed_dim", getattr(self.encoder, "embed_dim", obs_dim)))

        # Networks (SAC version)
        self.actor = ActorNetwork(embed_dim, act_dim, cfg).to(device)
        self.critic = CriticNetwork(embed_dim, act_dim, cfg).to(device)

        # Critic target (deep copy)
        self.critic_target = copy.deepcopy(self.critic).to(device)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        # optimizers
        lr = float(cfg.get("lr", 3e-4))

        # Critic optimizer updates critic + encoder
        critic_params = list(self.critic.parameters()) + list(self.encoder.parameters())
        self.critic_opt = optim.Adam(critic_params, lr=lr)

        # Actor optimizer updates actor only
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)

        # Alpha optimizer
        self.alpha_opt = optim.Adam([self.log_alpha], lr=lr)

        # store ablation mode for use in update steps
        self._ablation = {
            'init_scheme': init_scheme,
            'init_c': init_c,
            'init_eps': init_eps
        }

        print(f"[AblationS4SACAgent] constructed with ablation={self._ablation}")
        print(f"[AblationS4SACAgent] SAC hyperparams: gamma={self.gamma}, tau={self.tau}, init_alpha={init_alpha}")
        self._verify_modules_used()

    # ----------------------------
    # Encoder modification utilities
    # ----------------------------
    def _apply_ablation_to_encoder(self, init_scheme, init_c, init_eps, hippo_init_fn, device):
        """
        Iterate over encoder layers (assumes attribute `layers` or similar) and apply:
          - initialization of diag (log_lambda)
          - zeroing of P/Q for diag-only
          - forward monkeypatch if sign flip needed (positive init)
        """
        # find layers ModuleList (common name 'layers')
        layers = getattr(self.encoder, "layers", None)
        if layers is None:
            raise RuntimeError("Encoder has no attribute 'layers'")

        for idx, layer in enumerate(layers):
            if not hasattr(layer, "log_lambda"):
                continue

            H = int(getattr(layer, "hidden_dim", layer.log_lambda.shape[0]))

            # 1) initialization schemes
            if init_scheme == "hippo" and hippo_init_fn is not None:
                continue

            elif init_scheme == "zero":
                eps = max(init_eps, 1e-12)
                new_log_lambda = torch.log(torch.full((H,), eps, device=device))
                with torch.no_grad():
                    layer.log_lambda.data.copy_(new_log_lambda)

            elif init_scheme == "positive":
                low = max(init_eps, 1e-8)
                high = max(init_c, low + 1e-8)
                vals = (torch.rand(H, device=device) * (high - low) + low)
                new_log_lambda = torch.log(vals)
                with torch.no_grad():
                    layer.log_lambda.data.copy_(new_log_lambda)
                self._monkeypatch_s4cell_forward_sign(layer, sign=+1)
            else:
                # default: keep as is (likely hippo from original)
                pass

            # ensure parameters are trainable (default)
            if hasattr(layer, "P") and hasattr(layer, "Q"):
                layer.P.requires_grad = True
                layer.Q.requires_grad = True


    def _monkeypatch_s4cell_forward_sign(self, layer, sign=+1):
        """
        Replace the forward of an S4Cell-like layer to use Lambda = sign * exp(log_lambda)
        rather than the original (which uses -exp(log_lambda)).
        This replicates the original forward semantics but with sign configurable.
        """
        # Only do this once per layer
        if hasattr(layer, "_forward_monkeypatched") and layer._forward_monkeypatched:
            return

        def forward_with_sign(self_layer, u):
            # Reimplementation of S4Cell.forward but with sign control:
            # u: [B, T, input_dim]
            B, T, _ = u.shape
            device = u.device

            # Lambda with sign
            Lambda = sign * torch.exp(self_layer.log_lambda.to(device))  # shape [H]
            # ensure broadcasting works: Lambda * x where x [B,H] -> Lambda [H] broadcast ok

            x = torch.zeros(B, int(getattr(self_layer, "hidden_dim", Lambda.shape[0])), device=device)
            outputs = []
            for t in range(T):
                u_t = u[:, t]
                Bu = self_layer.B(u_t)
                # low-rank term (if P,Q present)
                if hasattr(self_layer, "Q") and hasattr(self_layer, "P"):
                    QTx = torch.matmul(x, self_layer.Q)
                    PQTx = torch.matmul(QTx, self_layer.P.T)
                else:
                    PQTx = 0.0
                x = Lambda * x + PQTx + Bu
                y = self_layer.C(x)
                outputs.append(y)
            return torch.stack(outputs, dim=1)

        # bind method
        layer.forward = types.MethodType(forward_with_sign, layer)
        layer._forward_monkeypatched = True

    # ----------------------------
    # Agent core SAC routines
    # ----------------------------
    def _verify_modules_used(self):
        info = self.get_network_info()
        print(f"[AblationS4SACAgent] 模块验证:")
        print(f"  ✅ Encoder params : {info['encoder_params']}")
        print(f"  ✅ Actor params   : {info['actor_params']}")
        print(f"  ✅ Critic params  : {info['critic_params']}")
        print(f"  ✅ Total params   : {info['total_params']}")
        print(f"  ✅ Ablation config: {self._ablation}")

        assert hasattr(self, "encoder"), "缺少 encoder 模块"
        assert hasattr(self, "actor"), "缺少 actor 模块"
        assert hasattr(self, "critic"), "缺少 critic 模块"
        print("  ✅ 所有模块检查通过")

    def _actor_action(self, state, deterministic=False):
        """
        Given encoder output 'state' [B, embed_dim], return action tensor [B, act_dim].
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
        st_enc = self.encoder(st)
        st2_enc = self.encoder(st2)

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
        Actor update. If ablation 'encoder_update' == 'both' then encoder gradients flow
        (i.e., do not detach encoder outputs). Otherwise encoder outputs are detached.
        Also update log_alpha (learnable) to match target entropy.
        """
        self.total_it += 1
        actor_loss_val = 0.0

        st_enc = self.encoder(st)
        # detach encoder if training scheme is critic-only
        st_for_actor = st_enc.detach()

        # sample actions and logp
        a_pred, logp = self.actor.sample(st_for_actor)
        # Q estimates (current critics)
        q1_val, q2_val = self.critic(st_for_actor, a_pred)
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