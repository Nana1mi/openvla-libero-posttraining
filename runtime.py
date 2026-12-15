"""SmolVLA and LIBERO-Spatial, adapted from 2026-12-11 paired_interaction.py."""
import hashlib
import random
import time

import numpy as np
import torch
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env_pre_post_processors, make_task_env
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


SUITE = 'libero_spatial'
BUDGET = 220
CHECKPOINT_REVISION = 'a24f1f380461b665158d52acd140152c79e8b36d'


def digest(value):
    """Hash shaped, typed numerical data and structured Python state."""
    h = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().numpy()
        if isinstance(item, np.ndarray):
            h.update(repr(('ndarray', item.dtype.str, item.shape)).encode())
            h.update(item.tobytes(order='C'))
        elif isinstance(item, dict):
            h.update(repr(('dict', len(item))).encode())
            for key in sorted(item):
                add(key)
                add(item[key])
        elif isinstance(item, (list, tuple)):
            h.update(repr((type(item).__name__, len(item))).encode())
            for element in item:
                add(element)
        elif item is None or isinstance(item, (str, bool, int, float, np.generic)):
            h.update(repr(item).encode() + b'\0')
        else:
            raise TypeError(f'Unrecognized state field type {type(item)}')

    add(value)
    return h.hexdigest()


class FrozenPolicy:
    def __init__(self, checkpoint, device):
        self.device = device
        config = SmolVLAConfig.from_pretrained(checkpoint)
        config.load_vlm_weights = False
        config.device = device
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True).eval()
        if config.chunk_size != 50 or config.n_obs_steps != 1 or config.rtc_config is not None:
            raise ValueError('Expected the frozen 50-action one-observation checkpoint without RTC')
        self.preprocess, self.postprocess = make_pre_post_processors(
            config, checkpoint, preprocessor_overrides={'device_processor': {'device': device}}
        )
        self.query_seconds = []
        self.preprocess_seconds = []
        self.model_seconds = []
        self.postprocess_seconds = []

    def query(self, obs, task, env_pre, env_post, key):
        start = time.perf_counter()
        self.policy.reset()
        batch = prepare_canonical_observation(obs)
        batch['task'] = task
        generator = torch.Generator(device=self.device).manual_seed(key)
        config = self.policy.config
        shape = (1, config.chunk_size, config.max_action_dim)
        with torch.inference_mode():
            noise = torch.randn(shape, generator=generator, device=self.device)
            batch = self.preprocess(env_pre(batch))
            if self.device == 'cuda':
                torch.cuda.synchronize()
            model_start = time.perf_counter()
            actions = self.policy.predict_action_chunk(batch, noise=noise)
            self.raw = actions.detach().cpu().clone()
            self.batch = {k:v.detach().cpu().clone() for k,v in batch.items() if isinstance(v,torch.Tensor)}
            if self.device == 'cuda':
                torch.cuda.synchronize()
            postprocess_start = time.perf_counter()
            actions = env_post({'action': self.postprocess(actions.squeeze(0))})['action']
            result = actions.cpu().numpy().copy()
        finish = time.perf_counter()
        self.query_seconds.append(finish - start)
        self.preprocess_seconds.append(model_start - start)
        self.model_seconds.append(postprocess_start - model_start)
        self.postprocess_seconds.append(finish - postprocess_start)
        if result.shape != (50, 7) or not np.isfinite(result).all():
            raise RuntimeError(f'Invalid policy action chunk {result.shape}')
        return result


class Episode:
    def __init__(self, task, policy, emit):
        self.task = task
        self.policy = policy
        self.emit = emit
        config = LiberoEnvConfig(task=SUITE, task_ids=[task], observation_height=256, observation_width=256,
                                 episode_length=BUDGET, init_states=False, hard_reset=True)
        self.env = make_task_env(config, SUITE, task)
        self.env_pre, self.env_post = make_env_pre_post_processors(config, policy.policy.config)
        self.step_seconds = []
        self.reset_count = 0
        self.warmup_steps = 0
        self.sparse_enabled = False
        self.renderers = set()

    def reset(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if self.policy.device == 'cuda':
            torch.cuda.manual_seed(seed)
        self.obs, _ = self.env.reset(seed=seed)
        self.raw_env = self.env._envs[0].unwrapped
        self.domain = self.raw_env._env.env
        self.robot = self.domain.robots[0]
        self.sim = self.domain.sim
        if not self.renderers:
            from OpenGL import GL
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            self.renderers.add(renderer)
            self.emit('render_backend', task=self.task, renderer=renderer,
                      cuda_available=torch.cuda.is_available())
            if self.policy.device == 'cpu' and 'llvmpipe' not in renderer.lower():
                raise RuntimeError(f'Unexpected software-renderer backend: {renderer}')
        self._original_render = self.sim.render
        self._cached_renders = {}
        self._draw_images = True
        self.rendered_at_step = True

        def render(*args, **kwargs):
            if args or kwargs.get('depth') or kwargs.get('segmentation'):
                raise RuntimeError('Expected a pair of RGB-only LIBERO camera sensors')
            camera = kwargs['camera_name']
            if self._draw_images or camera not in self._cached_renders:
                self._cached_renders[camera] = self._original_render(**kwargs)
            return self._cached_renders[camera]

        self.sim.render = render
        self.task_text = list(self.env.call('task_description'))
        self.goals = self.domain.parsed_problem['goal_state']
        self.target = self.goals[0][1]
        target = self.domain.get_object(self.target)
        self.target_body = self.domain.obj_body_id[self.target]
        geom_id = self.sim.model.geom_name2id
        self.target_geoms = {geom_id(name) for name in target.contact_geoms}
        self.fingers = [
            {geom_id(name) for name in self.robot.gripper.important_geoms[side]}
            for side in ('left_fingerpad', 'right_fingerpad')
        ]
        self.reset_count += 1
        self.warmup_steps += self.raw_env.num_steps_wait
        self.used = 0
        self.success = self.terminated = self.truncated = False
        self.reward = 0.0
        self.target_z0 = float(self.sim.data.body_xpos[self.target_body, 2])

    def query(self, obs, key):
        return self.policy.query(obs, self.task_text, self.env_pre, self.env_post, key)

    def step(self, action, *, images=True):
        self._draw_images = images
        self.rendered_at_step = images
        start = time.perf_counter()
        self.obs, reward, terminal, truncation, _ = self.env.step(action[None, :])
        self.step_seconds.append(time.perf_counter() - start)
        self.used += 1
        self.success = bool(self.domain._check_success())
        self.reward = float(reward[0])
        self.terminated, self.truncated = bool(terminal[0]), bool(truncation[0])
        return self.physical()

    def physical(self):
        touched = set()
        for item in self.sim.data.contact[:self.sim.data.ncon]:
            if item.geom1 in self.target_geoms:
                touched.add(item.geom2)
            if item.geom2 in self.target_geoms:
                touched.add(item.geom1)
        fingers = [bool(finger & touched) for finger in self.fingers]
        pos = self.sim.data.body_xpos[self.target_body]
        ee_pos = self.sim.data.site_xpos[self.robot.eef_site_id]
        return {'finger_contacts': fingers, 'lift_m': float(pos[2] - self.target_z0),
                'target_xyz': pos.tolist(), 'eef_target_distance_m': float(np.linalg.norm(ee_pos - pos)),
                'predicates': [bool(self.domain._eval_predicate(goal)) for goal in self.goals]}

