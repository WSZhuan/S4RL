# agents/ssmrl_base_agent.py
import abc
import torch
import numpy as np
import inspect

class SSMRLBaseAgent(abc.ABC):
    """
    Base agent for SSM + RL style agents.
    Responsibilities:
      - hold encoder, replay buffer, batch_size, device
      - provide select_action(obs_seq) that encodes via self.encoder and calls _actor_action
      - provide store_transition(...) that is robust to several replay buffer APIs
      - provide update() which samples batch, converts to torch tensors and calls
        subclass methods _update_critics and _update_actor.
    Subclasses must implement:
      - _actor_action(state, deterministic=False) -> tensor action (unsquashed or already squashed - doc in subclass)
      - _update_critics(obs_batch, act_batch, rew_batch, next_obs_batch, done_batch)
      - _update_actor(obs_batch) or _update_actor(obs_batch, act_batch) depending on signature
    """
    def __init__(self, encoder, replay_buffer, batch_size, device=torch.device('cpu')):
        self.encoder = encoder
        self.replay_buffer = replay_buffer
        self.batch_size = int(batch_size)
        self.device = device
        self._training_done = False

    def select_action(self, obs_seq, deterministic=False):
        """
        obs_seq: numpy array or torch tensor of shape (N, obs_dim) or (seq_len, feat)
        Returns action as numpy array (1D)
        """
        # convert to tensor with batch dim
        if not torch.is_tensor(obs_seq):
            obs = torch.tensor(obs_seq, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            obs = obs_seq.unsqueeze(0).to(self.device)

        with torch.no_grad():
            state = self.encoder(obs)  # expect [1, embed_dim] or [1, ...]
            action = self._actor_action(state, deterministic)

        # convert to numpy and clamp
        if torch.is_tensor(action):
            a = action.detach().cpu().numpy()
        else:
            a = np.array(action)
        a = np.squeeze(a).astype(np.float32)
        a = np.clip(a, -1.0, 1.0)
        return a.reshape(-1)

    def store_transition(self, obs, action, reward, next_obs, done):
        """
        Robust storing into different replay buffer APIs;
        stores as numpy arrays (float32) to keep consistency.
        """
        rb = self.replay_buffer
        transition = (np.array(obs, dtype=np.float32),
                      np.array(action, dtype=np.float32),
                      float(reward),
                      np.array(next_obs, dtype=np.float32),
                      float(done))

        if hasattr(rb, 'push'):
            rb.push(transition)
        elif hasattr(rb, 'add'):
            rb.add(transition)
        elif hasattr(rb, 'append'):
            rb.append(transition)
        elif hasattr(rb, 'storage') and isinstance(rb.storage, list):
            rb.storage.append(transition)
            if hasattr(rb, 'max_size') and len(rb.storage) > rb.max_size:
                rb.storage.pop(0)
        else:
            raise RuntimeError("Unknown replay buffer API: cannot store transition")

    def update(self):
        """
        Sample a batch from replay buffer, convert to torch tensors and
        call subclass update methods. Returns (critic_loss, actor_loss).
        """
        rb = self.replay_buffer
        rb_len = 0
        if rb is not None:
            if hasattr(rb, 'storage'):
                rb_len = len(rb.storage)
            elif hasattr(rb, 'buffer'):
                rb_len = len(rb.buffer)
            else:
                try:
                    rb_len = len(rb)
                except Exception:
                    rb_len = 0

        if rb_len < self.batch_size:
            return None, None

        batch = self.replay_buffer.sample(self.batch_size)
        obs_batch, act_batch, rew_batch, next_obs_batch, done_batch = batch

        obs_batch = torch.tensor(obs_batch, dtype=torch.float32, device=self.device)
        act_batch = torch.tensor(act_batch, dtype=torch.float32, device=self.device)
        rew_batch = torch.tensor(rew_batch, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_obs_batch = torch.tensor(next_obs_batch, dtype=torch.float32, device=self.device)
        done_batch = torch.tensor(done_batch, dtype=torch.float32, device=self.device).unsqueeze(1)

        critic_loss = self._update_critics(obs_batch, act_batch, rew_batch, next_obs_batch, done_batch)

        # auto-detect whether _update_actor expects action argument
        if not hasattr(self, "_actor_accepts_action"):
            try:
                sig = inspect.signature(self._update_actor)
                params = list(sig.parameters.values())
                if len(params) >= 1 and params[0].name == 'self':
                    param_count = max(0, len(params) - 1)
                else:
                    param_count = len(params)
                self._actor_accepts_action = (param_count >= 2)
            except Exception:
                self._actor_accepts_action = False

        if self._actor_accepts_action:
            actor_loss = self._update_actor(obs_batch, act_batch)
        else:
            actor_loss = self._update_actor(obs_batch)

        return critic_loss, actor_loss

    @abc.abstractmethod
    def _actor_action(self, state, deterministic=False):
        """Given encoded state return action tensor (subclasses decide if already tanh-ed)."""
        pass

    @abc.abstractmethod
    def _update_critics(self, obs_batch, act_batch, rew_batch, next_obs_batch, done_batch):
        """Perform critic(s) update; return critic loss (float)."""
        pass

    @abc.abstractmethod
    def _update_actor(self, obs_batch):
        """Perform actor update; return actor loss (float)."""
        pass
