import numpy as np, mujoco, gymnasium as gym
from gymnasium import spaces
import os
XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "creature.xml")
HALF = 0.8

def quat_from_euler(rx, ry, rz=0.0):
    q = np.zeros(4); mujoco.mju_euler2Quat(q, np.array([rx, ry, rz]), "xyz"); return q

class PalmEnv(gym.Env):
    def __init__(self, max_tilt_deg=25, frame_skip=4, ep_len=1000):
        self.m = mujoco.MjModel.from_xml_path(XML)
        self.d = mujoco.MjData(self.m)
        self.fs, self.ep_len, self.max_tilt = frame_skip, ep_len, np.radians(max_tilt_deg)
        self.torso = self.m.body("torso").id
        self.feet = [self.m.geom(f"foot_{k}").id for k in ["fl","fr","bl","br"]]
        self.palm_geom = self.m.geom("palm").id
        self.action_space = spaces.Box(-1, 1, (8,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim(),), np.float32)
        self.rng = np.random.default_rng()

    @staticmethod
    def obs_dim(): return 3 + 3 + 3 + 3 + 8 + 8 + 2 + 3 + 4

    def palm_pose(self, t):
        a = self.amp; f = self.freq; p = self.phase
        rx = a[0] * np.sin(2*np.pi*f[0]*t + p[0])
        ry = a[1] * np.sin(2*np.pi*f[1]*t + p[1])
        z = a[2] * np.sin(2*np.pi*f[2]*t + p[2])
        return np.array([0, 0, z]), quat_from_euler(rx, ry)

    def set_palm(self, pos, quat):
        self.d.mocap_pos[0] = pos; self.d.mocap_quat[0] = quat

    def new_target(self):
        r = self.rng.uniform(0, 0.5); th = self.rng.uniform(0, 2*np.pi)
        self.target = np.array([r*np.cos(th), r*np.sin(th)])

    def reset(self, seed=None, options=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        hard = self.rng.random() < 0.8
        self.amp = np.array([self.rng.uniform(0, self.max_tilt), self.rng.uniform(0, self.max_tilt),
                             self.rng.uniform(0, 0.08)]) * (1.0 if hard else 0.0)
        self.freq = self.rng.uniform(0.05, 0.4, 3); self.phase = self.rng.uniform(0, 2*np.pi, 3)
        pos, q = self.palm_pose(0.0); self.set_palm(pos, q)
        start = self.rng.uniform(-0.4, 0.4, 2)
        self.d.qpos[0:3] = [start[0], start[1], 0.25]
        self.d.qpos[3:7] = quat_from_euler(0, 0, self.rng.uniform(-np.pi, np.pi))
        self.d.qpos[7:] = [0, 0.7] * 4
        mujoco.mj_forward(self.m, self.d)
        self.t = 0; self.new_target()
        self.prev_dist = self.target_dist()
        return self.obs(), {}

    def palm_frame(self):
        R = self.d.xmat[self.m.body("palm").id].reshape(3, 3); p = self.d.xpos[self.m.body("palm").id]
        return R, p

    def torso_local(self):
        R, p = self.palm_frame()
        return R.T @ (self.d.xpos[self.torso] - p)

    def target_dist(self): return np.linalg.norm(self.torso_local()[:2] - self.target)

    def foot_contacts(self):
        c = np.zeros(4)
        for i in range(self.d.ncon):
            con = self.d.contact[i]; g = {con.geom1, con.geom2}
            if self.palm_geom in g:
                for k, fid in enumerate(self.feet):
                    if fid in g: c[k] = 1
        return c

    def obs(self):
        R, p = self.palm_frame()
        Rt = self.d.xmat[self.torso].reshape(3, 3)
        loc = R.T @ (self.d.xpos[self.torso] - p)
        Rrel = R.T @ Rt
        up = Rrel.T @ np.array([0, 0, 1])
        grav = Rt.T @ np.array([0, 0, -1])
        v = Rt.T @ self.d.qvel[0:3]; w = self.d.qvel[3:6]
        tgt = (Rrel.T @ np.array([*(self.target - loc[:2]), 0]))[:2]
        return np.concatenate([loc, up, grav, v, self.d.qpos[7:]/50.0, self.d.qvel[6:]/10.0,
                               tgt, w*0.1, self.foot_contacts()]).astype(np.float32)

    def step(self, a):
        self.d.ctrl[:] = a
        for _ in range(self.fs):
            pos, q = self.palm_pose(self.d.time); self.set_palm(pos, q)
            mujoco.mj_step(self.m, self.d)
        self.t += 1
        loc = self.torso_local()
        dist = self.target_dist()
        R, _ = self.palm_frame(); Rt = self.d.xmat[self.torso].reshape(3, 3)
        upright = (R.T @ Rt)[2, 2]
        speed = (self.prev_dist - dist) / (self.fs * self.m.opt.timestep)
        r = 2.0 * np.clip(speed, -1, 1)
        r += 0.2 * upright + 0.5 * (dist < 0.08) - 0.02 * np.square(a).sum()
        self.prev_dist = dist
        if self.t % 250 == 0: self.new_target(); self.prev_dist = self.target_dist()
        fell = abs(loc[0]) > HALF or abs(loc[1]) > HALF or loc[2] < -0.05 or upright < 0.2
        if fell: r -= 10
        return self.obs(), float(r), bool(fell), self.t >= self.ep_len, {}
